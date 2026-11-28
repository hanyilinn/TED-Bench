"""Faithful PyTorch implementation of MTGNet (Mamba-Transformer Spectrally Guided EEG Denoiser).

Implemented strictly from:
  Jinchen Hu, Zhongke Gao, Yushi Hao, Shangbin Xie, Xiaoyang Li, Qing Cai, and Jianpeng An,
  "MTGNet: a task-oriented and spectrally guided framework for EEG denoising",
  Journal of Neural Engineering, vol. 23, 056020, Sept. 2026.
  DOI: 10.1088/1741-2552/ae9ef1.

Key architectural & training fidelity:
  - STFT front-end: 256-point Hann window, hop size 32 on 2 s @ 256 Hz (512 samples)
    -> [B, 4, T, F] = [M_tilde, Phi, S_R_tilde, S_I_tilde] with power-law compression (c=0.3).
  - Spectrally Aware Guidance Network (Fig. 4, ~0.35M params): parallel macro (k=7) and
    micro (k=3) 2D-CNN branches distilling [S_R_tilde, S_I_tilde] into 3-class severity
    probability vector P in R^{B x 3} (low/medium/high noise intervals).
  - CMGAN-style Encoder & Decoder (C=128 channels) with Dilated DenseNet blocks and 2x
    frequency down/up-sampling predicting complex spectrum [S_R_hat, S_I_hat] -> iSTFT.
  - L = 6 Parallel Mamba-Transformer (MT) blocks (Fig. 3, ~11.97M backbone + ~0.33M LoRA):
      * 4-Directional Scanning Mamba (SS2D, d_inner=256, d_state=16) with LoRA (r=8, alpha=16)
        on the selective-scan (Delta, B, C) projection (pure-PyTorch vectorized scan).
      * Frequency-Time Transformer (FT-Transformer: 4 heads, d_ff=384, SwiGLU) with LoRA
        (r=8, alpha=16) on Value projection W_V only.
      * 2D-CNN parallel fusion + projected Guidance feature G injection (Eq. 1-2).
  - Multi-domain optimization objective (Eq. 4-6, 11): 0.1*L_RI + 0.1*L_M + 0.6*L_T-RRMSE
    (+ optional Spectrum Evaluator TACR / LoRA task adaptation).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from mtb_eeg.denoiser.base import BaseDenoiser, overlap_add_1d
from mtb_eeg.denoiser.denoflow import apply_zero_phase_bandpass

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU / Windows fallback
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _triton_scan_fwd_kernel(
        u_ptr,
        dt_ptr,
        B_ptr,
        C_ptr,
        A_ptr,
        D_ptr,
        y_ptr,
        h_ptr,
        N,
        L: tl.constexpr,
        D: tl.constexpr,
        S: tl.constexpr,
        stride_un,
        stride_ul,
        stride_ud,
        stride_bn,
        stride_bl,
        stride_bs,
        stride_ad,
        stride_as,
        stride_hn,
        stride_hl,
        stride_hd,
        stride_hs,
        BLOCK_D: tl.constexpr,
        SAVE_H: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        offs_s = tl.arange(0, S)
        mask_d = offs_d < D

        a_val = tl.load(
            A_ptr + offs_d[:, None] * stride_ad + offs_s[None, :] * stride_as,
            mask=mask_d[:, None],
            other=0.0,
        ).to(tl.float32)
        d_val = tl.load(D_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        h = tl.zeros((BLOCK_D, S), dtype=tl.float32)

        u_base = u_ptr + pid_n * stride_un + offs_d * stride_ud
        dt_base = dt_ptr + pid_n * stride_un + offs_d * stride_ud
        y_base = y_ptr + pid_n * stride_un + offs_d * stride_ud
        B_base = B_ptr + pid_n * stride_bn + offs_s * stride_bs
        C_base = C_ptr + pid_n * stride_bn + offs_s * stride_bs
        if SAVE_H:
            h_base = h_ptr + pid_n * stride_hn + offs_d[:, None] * stride_hd + offs_s[None, :] * stride_hs

        for t in range(L):
            u_t = tl.load(u_base + t * stride_ul, mask=mask_d, other=0.0).to(tl.float32)
            dt_t = tl.load(dt_base + t * stride_ul, mask=mask_d, other=0.0).to(tl.float32)
            B_t = tl.load(B_base + t * stride_bl).to(tl.float32)
            C_t = tl.load(C_base + t * stride_bl).to(tl.float32)
            da_log = tl.maximum(tl.minimum(dt_t[:, None] * a_val, 0.0), -20.0)
            dA = tl.exp(da_log)
            h = dA * h + (dt_t * u_t)[:, None] * B_t[None, :]
            if SAVE_H:
                tl.store(h_base + t * stride_hl, h, mask=mask_d[:, None])
            y_t = tl.sum(h * C_t[None, :], axis=1) + u_t * d_val
            tl.store(y_base + t * stride_ul, y_t, mask=mask_d)

    @triton.jit
    def _triton_scan_bwd_kernel(
        u_ptr,
        dt_ptr,
        B_ptr,
        C_ptr,
        A_ptr,
        D_ptr,
        h_ptr,
        dy_ptr,
        du_ptr,
        ddt_ptr,
        dB_ptr,
        dC_ptr,
        dA_ptr,
        dD_ptr,
        N,
        L: tl.constexpr,
        D: tl.constexpr,
        S: tl.constexpr,
        stride_un,
        stride_ul,
        stride_ud,
        stride_bn,
        stride_bl,
        stride_bs,
        stride_ad,
        stride_as,
        stride_hn,
        stride_hl,
        stride_hd,
        stride_hs,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        offs_s = tl.arange(0, S)
        mask_d = offs_d < D

        a_val = tl.load(
            A_ptr + offs_d[:, None] * stride_ad + offs_s[None, :] * stride_as,
            mask=mask_d[:, None],
            other=0.0,
        ).to(tl.float32)
        d_val = tl.load(D_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        u_base = u_ptr + pid_n * stride_un + offs_d * stride_ud
        dt_base = dt_ptr + pid_n * stride_un + offs_d * stride_ud
        dy_base = dy_ptr + pid_n * stride_un + offs_d * stride_ud
        du_base = du_ptr + pid_n * stride_un + offs_d * stride_ud
        ddt_base = ddt_ptr + pid_n * stride_un + offs_d * stride_ud
        B_base = B_ptr + pid_n * stride_bn + offs_s * stride_bs
        C_base = C_ptr + pid_n * stride_bn + offs_s * stride_bs
        dB_base = dB_ptr + pid_n * stride_bn + offs_s * stride_bs
        dC_base = dC_ptr + pid_n * stride_bn + offs_s * stride_bs
        h_base = h_ptr + pid_n * stride_hn + offs_d[:, None] * stride_hd + offs_s[None, :] * stride_hs

        dh = tl.zeros((BLOCK_D, S), dtype=tl.float32)
        dA_acc = tl.zeros((BLOCK_D, S), dtype=tl.float32)
        dD_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for idx in range(L):
            t = L - 1 - idx
            u_t = tl.load(u_base + t * stride_ul, mask=mask_d, other=0.0).to(tl.float32)
            dt_t = tl.load(dt_base + t * stride_ul, mask=mask_d, other=0.0).to(tl.float32)
            dy_t = tl.load(dy_base + t * stride_ul, mask=mask_d, other=0.0).to(tl.float32)
            B_t = tl.load(B_base + t * stride_bl).to(tl.float32)
            C_t = tl.load(C_base + t * stride_bl).to(tl.float32)
            h_t = tl.load(h_base + t * stride_hl, mask=mask_d[:, None], other=0.0).to(tl.float32)
            if t > 0:
                h_prev = tl.load(h_base + (t - 1) * stride_hl, mask=mask_d[:, None], other=0.0).to(tl.float32)
            else:
                h_prev = tl.zeros((BLOCK_D, S), dtype=tl.float32)

            dh = dh + dy_t[:, None] * C_t[None, :]
            dC_t = tl.sum(dy_t[:, None] * h_t, axis=0)
            tl.atomic_add(dC_base + t * stride_bl, dC_t)
            dD_acc += dy_t * u_t

            prod = dt_t[:, None] * a_val
            in_range = (prod >= -20.0) & (prod <= 0.0)
            da_log = tl.maximum(tl.minimum(prod, 0.0), -20.0)
            dA = tl.exp(da_log)

            d_dA_log = tl.where(in_range, dh * dA * h_prev, 0.0)
            dA_acc += d_dA_log * dt_t[:, None]
            d_dtu = tl.sum(dh * B_t[None, :], axis=1)
            du_t = dy_t * d_val + d_dtu * dt_t
            ddt_t = d_dtu * u_t + tl.sum(d_dA_log * a_val, axis=1)
            dB_t = tl.sum(dh * (dt_t * u_t)[:, None], axis=0)

            tl.store(du_base + t * stride_ul, du_t, mask=mask_d)
            tl.store(ddt_base + t * stride_ul, ddt_t, mask=mask_d)
            tl.atomic_add(dB_base + t * stride_bl, dB_t)
            dh = dh * dA

        tl.atomic_add(
            dA_ptr + offs_d[:, None] * stride_ad + offs_s[None, :] * stride_as,
            dA_acc,
            mask=mask_d[:, None],
        )
        tl.atomic_add(dD_ptr + offs_d, dD_acc, mask=mask_d)

    class _TritonSelectiveScan(torch.autograd.Function):
        @staticmethod
        def forward(ctx, u, dt, B_t, C_t, A, D):
            u_c = u.float().contiguous()
            dt_c = dt.float().contiguous()
            B_c = B_t.float().contiguous()
            C_c = C_t.float().contiguous()
            A_c = A.float().contiguous()
            D_c = D.float().contiguous()
            n, seq_len, d_dim = u_c.shape
            s_dim = A_c.shape[-1]
            y = torch.empty_like(u_c)
            save_h = bool(ctx.needs_input_grad and any(ctx.needs_input_grad))
            h = (
                torch.empty((n, seq_len, d_dim, s_dim), device=u.device, dtype=torch.float32)
                if save_h
                else torch.empty((1, 1, 1, 1), device=u.device, dtype=torch.float32)
            )
            block_d = 64 if d_dim >= 64 else 32
            grid = (n, triton.cdiv(d_dim, block_d))
            _triton_scan_fwd_kernel[grid](
                u_c,
                dt_c,
                B_c,
                C_c,
                A_c,
                D_c,
                y,
                h,
                n,
                seq_len,
                d_dim,
                s_dim,
                u_c.stride(0),
                u_c.stride(1),
                u_c.stride(2),
                B_c.stride(0),
                B_c.stride(1),
                B_c.stride(2),
                A_c.stride(0),
                A_c.stride(1),
                h.stride(0),
                h.stride(1),
                h.stride(2),
                h.stride(3),
                BLOCK_D=block_d,
                SAVE_H=save_h,
            )
            if save_h:
                ctx.save_for_backward(u_c, dt_c, B_c, C_c, A_c, D_c, h)
            ctx.orig_dtype = u.dtype
            ctx.a_dtype = A.dtype
            ctx.d_dtype = D.dtype
            return y.to(u.dtype)

        @staticmethod
        def backward(ctx, dy):
            u_c, dt_c, B_c, C_c, A_c, D_c, h = ctx.saved_tensors
            dy_c = dy.float().contiguous()
            n, seq_len, d_dim = u_c.shape
            s_dim = A_c.shape[-1]
            du = torch.empty_like(u_c)
            ddt = torch.empty_like(dt_c)
            dB = torch.zeros_like(B_c)
            dC = torch.zeros_like(C_c)
            dA = torch.zeros_like(A_c)
            dD = torch.zeros_like(D_c)
            block_d = 64 if d_dim >= 64 else 32
            grid = (n, triton.cdiv(d_dim, block_d))
            _triton_scan_bwd_kernel[grid](
                u_c,
                dt_c,
                B_c,
                C_c,
                A_c,
                D_c,
                h,
                dy_c,
                du,
                ddt,
                dB,
                dC,
                dA,
                dD,
                n,
                seq_len,
                d_dim,
                s_dim,
                u_c.stride(0),
                u_c.stride(1),
                u_c.stride(2),
                B_c.stride(0),
                B_c.stride(1),
                B_c.stride(2),
                A_c.stride(0),
                A_c.stride(1),
                h.stride(0),
                h.stride(1),
                h.stride(2),
                h.stride(3),
                BLOCK_D=block_d,
            )
            return (
                du.to(ctx.orig_dtype),
                ddt.to(ctx.orig_dtype),
                dB.to(ctx.orig_dtype),
                dC.to(ctx.orig_dtype),
                dA.to(ctx.a_dtype),
                dD.to(ctx.d_dtype),
            )


class _LoRALinear(nn.Module):
    """Linear layer with parallel Low-Rank Adaptation (r=8, alpha=16, dropout=0.1)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rank: int = 8,
        alpha: float = 16.0,
        lora_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.rank = int(rank)
        self.scaling = float(alpha) / max(1, self.rank)
        self.lora_drop = nn.Dropout(lora_dropout)
        self.lora_A = nn.Parameter(torch.empty(self.rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.rank > 0:
            lora_out = F.linear(F.linear(self.lora_drop(x), self.lora_A), self.lora_B)
            out = out + self.scaling * lora_out
        return out


class _DilatedDenseNet2d(nn.Module):
    """CMGAN-style 4-layer dilated DenseNet2d over (T, F) spectrogram."""

    def __init__(self, channels: int = 128, depth: int = 4) -> None:
        super().__init__()
        self.depth = int(depth)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.acts = nn.ModuleList()
        for i in range(self.depth):
            dil = 2 ** i
            in_ch = channels * (i + 1)
            self.convs.append(
                nn.Conv2d(in_ch, channels, kernel_size=(3, 3), padding=(dil, dil), dilation=(dil, dil))
            )
            self.norms.append(nn.InstanceNorm2d(channels, affine=True))
            self.acts.append(nn.PReLU(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [x]
        for conv, norm, act in zip(self.convs, self.norms, self.acts):
            h = act(norm(conv(torch.cat(feats, dim=1))))
            feats.append(h)
        return feats[-1]


class _SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int = 128, d_ff: int = 384, dropout: float = 0.4) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff)
        self.w_up = nn.Linear(d_model, d_ff)
        self.w_down = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class _LoRAMHSA(nn.Module):
    """Multi-head self-attention with LoRA applied ONLY to V projection (Section 3.1)."""

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        dropout: float = 0.4,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.d_head = self.d_model // self.nhead
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = _LoRALinear(
            d_model, d_model, rank=lora_rank, alpha=lora_alpha, lora_dropout=lora_dropout
        )
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, L, D]
        n, l, d = x.shape
        q = self.q_proj(x).view(n, l, self.nhead, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(n, l, self.nhead, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(n, l, self.nhead, self.d_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(n, l, d)
        return self.resid_drop(self.out_proj(out))


class _FTTransformerBranch(nn.Module):
    """Frequency-Domain Attention -> SwiGLU -> Time-Domain Attention -> SwiGLU (Fig. 3)."""

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        d_ff: int = 384,
        dropout: float = 0.4,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.norm_f1 = nn.LayerNorm(d_model)
        self.attn_f = _LoRAMHSA(d_model, nhead, dropout, lora_rank=lora_rank, lora_alpha=lora_alpha)
        self.norm_f2 = nn.LayerNorm(d_model)
        self.ffn_f = _SwiGLUFFN(d_model, d_ff, dropout)

        self.norm_t1 = nn.LayerNorm(d_model)
        self.attn_t = _LoRAMHSA(d_model, nhead, dropout, lora_rank=lora_rank, lora_alpha=lora_alpha)
        self.norm_t2 = nn.LayerNorm(d_model)
        self.ffn_t = _SwiGLUFFN(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F, C]
        b, t, f, c = x.shape
        # Frequency-domain attention: [B*T, F, C]
        xf = x.reshape(b * t, f, c)
        xf = xf + self.attn_f(self.norm_f1(xf))
        xf = xf + self.ffn_f(self.norm_f2(xf))
        # Time-domain attention: [B*F, T, C]
        xt = xf.view(b, t, f, c).transpose(1, 2).contiguous().view(b * f, t, c)
        xt = xt + self.attn_t(self.norm_t1(xt))
        xt = xt + self.ffn_t(self.norm_t2(xt))
        return xt.view(b, f, t, c).transpose(1, 2).contiguous()


class _SS2DMambaBranch(nn.Module):
    """Pure-PyTorch 4-Directional Selective-Scan Mamba (SS2D) branch (Fig. 3, Eq. 1).

    Uses exact selective state-space recurrence across 4 scan directions (T-fwd, T-bwd,
    F-fwd, F-bwd) with d_inner=256, d_state=16, and LoRA on the (Delta, B, C) projection.
    On MTGNet's compact spectrogram grid (T=17, F'=65), vectorized 1D scans along T and F
    execute rapidly on both GPU and CPU with zero external CUDA-extension dependencies.
    """

    def __init__(
        self,
        d_model: int = 128,
        d_inner: int = 256,
        d_state: int = 16,
        dt_rank: int = 16,
        dropout: float = 0.4,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_inner = int(d_inner)
        self.d_state = int(d_state)
        self.dt_rank = int(dt_rank)

        self.in_norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_inner * 2)
        self.dw_conv = nn.Conv2d(d_inner, d_inner, kernel_size=3, padding=1, groups=d_inner)

        # Input-dependent projection for 4 directions (Delta, B, C) WITH LoRA (Section 3.1)
        self.x_proj = _LoRALinear(
            d_inner,
            4 * (self.dt_rank + 2 * self.d_state),
            bias=False,
            rank=lora_rank,
            alpha=lora_alpha,
        )
        self.dt_projs = nn.ModuleList([nn.Linear(self.dt_rank, d_inner) for _ in range(4)])
        # S4D-Real diagonal log-A initialization per direction
        a_init = torch.arange(1, d_state + 1, dtype=torch.float32).view(1, 1, d_state).repeat(4, d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(4, d_inner))

        self.out_norm = nn.LayerNorm(d_inner)
        self.out_proj = nn.Linear(d_inner, d_model)
        self.drop = nn.Dropout(dropout)

    def _scan_1d(
        self,
        u: torch.Tensor,
        dt: torch.Tensor,
        B_t: torch.Tensor,
        C_t: torch.Tensor,
        A: torch.Tensor,
        D: torch.Tensor,
    ) -> torch.Tensor:
        """Exact selective scan over axis L for u: [N, L, D_in], dt: [N, L, D_in], B/C: [N, L, S]."""
        d_s = A.shape[-1]
        if _HAS_TRITON and u.is_cuda and (d_s & (d_s - 1) == 0):
            return _TritonSelectiveScan.apply(u, F.softplus(dt.float()), B_t, C_t, A, D)
        # CPU / fallback exact float32 recurrence
        orig_dtype = u.dtype
        u_f = u.float()
        dt_f = F.softplus(dt.float())
        B_f = B_t.float()
        C_f = C_t.float()
        A_f = A.float()  # [D_in, S], negative

        n, seq_len, d_in = u_f.shape
        A_b = A_f.unsqueeze(0)  # [1, D_in, S]
        dt_u = dt_f * u_f  # [N, L, D_in]

        h = torch.zeros((n, d_in, d_s), device=u.device, dtype=torch.float32)
        ys = []
        for t in range(seq_len):
            dA_t = torch.exp(torch.clamp(dt_f[:, t].unsqueeze(-1) * A_b, min=-20.0, max=0.0))
            dBu_t = dt_u[:, t].unsqueeze(-1) * B_f[:, t].unsqueeze(1)
            h = dA_t * h + dBu_t
            y_t = (h * C_f[:, t].unsqueeze(1)).sum(dim=-1)
            ys.append(y_t)
        y = torch.stack(ys, dim=1) + u_f * D.float().view(1, 1, d_in)
        return y.to(orig_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F, C]
        b, t, f, _ = x.shape
        xz = self.in_proj(self.in_norm(x))
        x_m, z = xz.chunk(2, dim=-1)  # each [B, T, F, d_inner]
        x_m = F.silu(self.dw_conv(x_m.permute(0, 3, 1, 2)).permute(0, 2, 3, 1))

        # Project (dt_raw, B, C) for all 4 directions with LoRA
        p_all = self.x_proj(x_m)  # [B, T, F, 4*(dt_rank + 2*S)]
        p_dirs = p_all.chunk(4, dim=-1)
        A_all = -torch.exp(self.A_log)  # [4, d_inner, d_state]

        def _split(p: torch.Tensor, idx: int):
            dt_r, B_p, C_p = torch.split(p, [self.dt_rank, self.d_state, self.d_state], dim=-1)
            return self.dt_projs[idx](dt_r), B_p, C_p

        # Dir 0: along T forward ([B*F, T, D])
        dt0, B0, C0 = _split(p_dirs[0], 0)
        u_t = x_m.transpose(1, 2).contiguous().view(b * f, t, self.d_inner)
        y0 = self._scan_1d(
            u_t,
            dt0.transpose(1, 2).contiguous().view(b * f, t, self.d_inner),
            B0.transpose(1, 2).contiguous().view(b * f, t, self.d_state),
            C0.transpose(1, 2).contiguous().view(b * f, t, self.d_state),
            A_all[0],
            self.D[0],
        ).view(b, f, t, self.d_inner).transpose(1, 2)

        # Dir 1: along T backward
        dt1, B1, C1 = _split(p_dirs[1], 1)
        y1 = self._scan_1d(
            u_t.flip(1),
            dt1.transpose(1, 2).contiguous().view(b * f, t, self.d_inner).flip(1),
            B1.transpose(1, 2).contiguous().view(b * f, t, self.d_state).flip(1),
            C1.transpose(1, 2).contiguous().view(b * f, t, self.d_state).flip(1),
            A_all[1],
            self.D[1],
        ).flip(1).view(b, f, t, self.d_inner).transpose(1, 2)

        # Dir 2: along F forward ([B*T, F, D])
        dt2, B2, C2 = _split(p_dirs[2], 2)
        u_f = x_m.reshape(b * t, f, self.d_inner)
        y2 = self._scan_1d(
            u_f,
            dt2.reshape(b * t, f, self.d_inner),
            B2.reshape(b * t, f, self.d_state),
            C2.reshape(b * t, f, self.d_state),
            A_all[2],
            self.D[2],
        ).view(b, t, f, self.d_inner)

        # Dir 3: along F backward
        dt3, B3, C3 = _split(p_dirs[3], 3)
        y3 = self._scan_1d(
            u_f.flip(1),
            dt3.reshape(b * t, f, self.d_inner).flip(1),
            B3.reshape(b * t, f, self.d_state).flip(1),
            C3.reshape(b * t, f, self.d_state).flip(1),
            A_all[3],
            self.D[3],
        ).flip(1).view(b, t, f, self.d_inner)

        y = self.out_norm(0.25 * (y0 + y1 + y2 + y3)) * F.silu(z)
        return self.drop(self.out_proj(y))


class _MTBlock(nn.Module):
    """Parallel Mamba + FT-Transformer block with 2D-CNN fusion and Guidance injection (Fig. 3)."""

    def __init__(
        self,
        d_model: int = 128,
        d_inner: int = 256,
        d_state: int = 16,
        nhead: int = 4,
        d_ff: int = 384,
        dropout: float = 0.4,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.mamba = _SS2DMambaBranch(
            d_model=d_model, d_inner=d_inner, d_state=d_state, dropout=dropout,
            lora_rank=lora_rank, lora_alpha=lora_alpha,
        )
        self.ft_tf = _FTTransformerBranch(
            d_model=d_model, nhead=nhead, d_ff=d_ff, dropout=dropout,
            lora_rank=lora_rank, lora_alpha=lora_alpha,
        )
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(2 * d_model, d_model, kernel_size=3, padding=1),
            nn.InstanceNorm2d(d_model, affine=True),
            nn.PReLU(d_model),
        )
        self.guid_proj = nn.Linear(3, d_model)
        self.guid_conv = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=1),
            nn.InstanceNorm2d(d_model, affine=True),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor, guid_p: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F, C], guid_p: [B, 3]
        b, t, f, c = x.shape
        hm = self.mamba(x)
        ht = self.ft_tf(x)
        cat = torch.cat([hm, ht], dim=-1).permute(0, 3, 1, 2).contiguous()  # [B, 2C, T, F]
        fused = self.fuse_conv(cat)  # [B, C, T, F]

        g_vec = self.guid_proj(guid_p).view(b, c, 1, 1).expand(b, c, t, f)
        g_feat = self.guid_conv(g_vec)
        out = (fused + g_feat).permute(0, 2, 3, 1).contiguous()
        return x + out


class GuidanceNetwork(nn.Module):
    """Spectrally Aware Guidance Network (Section 3.2, Fig. 4, ~0.35M params).

    Processes real/imaginary STFT [S_R_tilde, S_I_tilde] through parallel macro (k=7)
    and micro (k=3) 2D-CNN branches into global noise-severity distribution P in R^{B x 3}.
    """

    def __init__(self, base_c: int = 8) -> None:
        super().__init__()
        c = int(base_c)
        # Fig. 4: 4 conv layers expanding channels to 8C while downsampling F -> F/8
        self.macro_stage1 = nn.Sequential(
            nn.Conv2d(2, c, kernel_size=(3, 7), stride=(1, 2), padding=(1, 3)),
            nn.BatchNorm2d(c),
            nn.ReLU(),
            nn.Conv2d(c, 2 * c, kernel_size=(3, 7), stride=(1, 2), padding=(1, 3)),
            nn.BatchNorm2d(2 * c),
            nn.ReLU(),
            nn.Conv2d(2 * c, 4 * c, kernel_size=(3, 7), stride=(1, 2), padding=(1, 3)),
            nn.BatchNorm2d(4 * c),
            nn.ReLU(),
            nn.Conv2d(4 * c, 8 * c, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(8 * c),
            nn.ReLU(),
        )
        self.micro_stage1 = nn.Sequential(
            nn.Conv2d(2, c, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1)),
            nn.BatchNorm2d(c),
            nn.ReLU(),
            nn.Conv2d(c, 2 * c, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1)),
            nn.BatchNorm2d(2 * c),
            nn.ReLU(),
            nn.Conv2d(2 * c, 4 * c, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1)),
            nn.BatchNorm2d(4 * c),
            nn.ReLU(),
            nn.Conv2d(4 * c, 8 * c, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(8 * c),
            nn.ReLU(),
        )
        self.pool = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1))
        self.macro_stage2 = nn.Sequential(
            nn.Conv2d(8 * c, 4 * c, kernel_size=(3, 7), padding=(1, 3)),
            nn.BatchNorm2d(4 * c),
            nn.ReLU(),
            nn.Conv2d(4 * c, 2 * c, kernel_size=(3, 7), padding=(1, 3)),
            nn.BatchNorm2d(2 * c),
            nn.ReLU(),
            nn.Conv2d(2 * c, c, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(c),
            nn.ReLU(),
            nn.Conv2d(c, 1, kernel_size=(3, 3), padding=(1, 1)),
            nn.ReLU(),
        )
        self.micro_stage2 = nn.Sequential(
            nn.Conv2d(8 * c, 4 * c, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(4 * c),
            nn.ReLU(),
            nn.Conv2d(4 * c, 2 * c, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(2 * c),
            nn.ReLU(),
            nn.Conv2d(2 * c, c, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(c),
            nn.ReLU(),
            nn.Conv2d(c, 1, kernel_size=(3, 3), padding=(1, 1)),
            nn.ReLU(),
        )
        self.adap = nn.AdaptiveAvgPool2d((8, 16))
        in_flat = 2 * 8 * 16  # 256
        self.mlp = nn.Sequential(
            nn.Linear(in_flat, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward_logits(self, spec_ri: torch.Tensor) -> torch.Tensor:
        # spec_ri: [B, 2, T, F]
        h1 = self.adap(self.macro_stage2(self.pool(self.macro_stage1(spec_ri)))).flatten(1)
        h2 = self.adap(self.micro_stage2(self.pool(self.micro_stage1(spec_ri)))).flatten(1)
        return self.mlp(torch.cat([h1, h2], dim=-1))

    def forward(self, spec_ri: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward_logits(spec_ri), dim=-1)


class MTGNet(nn.Module):
    """Complete MTGNet architecture (Section 3, L=6 MT blocks, C=128, ~12.6M params)."""

    def __init__(
        self,
        n_fft: int = 256,
        hop_length: int = 32,
        channels: int = 128,
        num_blocks: int = 6,
        nhead: int = 4,
        d_ff: int = 384,
        d_inner: int = 256,
        d_state: int = 16,
        dropout: float = 0.4,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        compress_factor: float = 0.3,
    ) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.channels = int(channels)
        self.compress_factor = float(compress_factor)
        self.register_buffer("stft_window", torch.hann_window(self.n_fft))

        self.guidance = GuidanceNetwork(base_c=8)

        # CMGAN-style Encoder (4 -> C, DenseNet, stride-2 along F)
        self.enc_in = nn.Sequential(
            nn.Conv2d(4, channels, kernel_size=1),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels),
        )
        self.enc_dense = _DilatedDenseNet2d(channels=channels, depth=4)
        self.enc_down = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1)),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels),
        )

        # L=6 Parallel Mamba-Transformer blocks
        self.mt_blocks = nn.ModuleList([
            _MTBlock(
                d_model=channels, d_inner=d_inner, d_state=d_state,
                nhead=nhead, d_ff=d_ff, dropout=dropout,
                lora_rank=lora_rank, lora_alpha=lora_alpha,
            )
            for _ in range(num_blocks)
        ])

        # CMGAN-style Complex & Magnitude Decoder
        self.dec_dense = _DilatedDenseNet2d(channels=channels, depth=4)
        self.dec_up = nn.Sequential(
            nn.ConvTranspose2d(channels, channels, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1)),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels),
        )
        self.dec_complex = nn.Conv2d(channels, 2, kernel_size=1)
        self.dec_mask = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=1),
            nn.PReLU(channels // 2),
            nn.Conv2d(channels // 2, 1, kernel_size=1),
            nn.ReLU(),
        )

    def _stft_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, L]
        spec = torch.stft(
            x.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.stft_window.to(x.device),
            return_complex=True,
            center=True,
        )  # [B, F, T]
        spec = spec.transpose(1, 2).contiguous()  # [B, T, F]
        mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-10)
        phase = torch.atan2(spec.imag, spec.real + 1e-10)
        mag_c = mag.pow(self.compress_factor)
        sr_c = mag_c * torch.cos(phase)
        si_c = mag_c * torch.sin(phase)
        return mag_c, phase, sr_c, si_c

    def _istft_from_compressed(self, sr_hat: torch.Tensor, si_hat: torch.Tensor, length: int) -> torch.Tensor:
        mag_c = torch.sqrt(sr_hat.float().pow(2) + si_hat.float().pow(2) + 1e-10)
        phase = torch.atan2(si_hat.float(), sr_hat.float() + 1e-10)
        mag = mag_c.clamp(max=20.0).pow(1.0 / self.compress_factor)
        spec_c = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase)).transpose(1, 2).contiguous()
        return torch.istft(
            spec_c,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.stft_window.to(sr_hat.device),
            length=length,
            center=True,
        )

    def forward_with_aux(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        squeeze = x.ndim == 2
        x_2d = x if squeeze else x.squeeze(1)
        orig_len = x_2d.shape[-1]

        mag_c, phase, sr_c, si_c = self._stft_features(x_2d)
        feat_in = torch.stack([mag_c, phase, sr_c, si_c], dim=1).to(x.dtype)  # [B, 4, T, F]
        guid_in = torch.stack([sr_c, si_c], dim=1).to(x.dtype)  # [B, 2, T, F]

        guid_logits = self.guidance.forward_logits(guid_in)
        guid_p = F.softmax(guid_logits, dim=-1)

        e0 = self.enc_dense(self.enc_in(feat_in))  # [B, C, T, F]
        h = self.enc_down(e0)  # [B, C, T, F']
        h_seq = h.permute(0, 2, 3, 1).contiguous()  # [B, T, F', C]
        for blk in self.mt_blocks:
            if self.training and h_seq.requires_grad:
                h_seq = grad_checkpoint(blk, h_seq, guid_p, use_reentrant=False)
            else:
                h_seq = blk(h_seq, guid_p)
        h = h_seq.permute(0, 3, 1, 2).contiguous()

        d = self.dec_up(self.dec_dense(h))
        if d.shape[-1] != e0.shape[-1]:
            d = F.interpolate(d, size=(e0.shape[-2], e0.shape[-1]), mode="bilinear", align_corners=False)
        d = d + e0

        # Residual complex + magnitude refinement in compressed STFT domain
        mask = self.dec_mask(d).squeeze(1)  # [B, T, F]
        res_ri = self.dec_complex(d)  # [B, 2, T, F]
        sr_hat = mag_c * mask * torch.cos(phase) + res_ri[:, 0]
        si_hat = mag_c * mask * torch.sin(phase) + res_ri[:, 1]
        x_hat = self._istft_from_compressed(sr_hat, si_hat, length=orig_len).to(x.dtype)
        return {
            "x_hat": x_hat if squeeze else x_hat.unsqueeze(1),
            "sr_hat": sr_hat,
            "si_hat": si_hat,
            "guid_logits": guid_logits,
            "guid_p": guid_p,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(x)["x_hat"]

    def freeze_backbone_for_lora(self) -> int:
        """Freeze pretrained backbone + Guidance Network, leaving only LoRA params trainable."""
        n_train = 0
        for name, p in self.named_parameters():
            is_lora = ("lora_A" in name) or ("lora_B" in name)
            p.requires_grad_(is_lora)
            if is_lora:
                n_train += p.numel()
        return n_train

    def compute_training_loss(
        self,
        clean: torch.Tensor,
        noisy: torch.Tensor,
        *,
        train_guidance: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Official MTGNet Eq. (4)-(6), (11) multi-domain loss + Guidance CE supervision."""
        c_2d = clean if clean.ndim == 2 else clean.squeeze(1)
        n_2d = noisy if noisy.ndim == 2 else noisy.squeeze(1)
        out = self.forward_with_aux(n_2d)

        # Clean target compressed STFT
        mag_gt, _, sr_gt, si_gt = self._stft_features(c_2d)
        sr_hat = out["sr_hat"].float()
        si_hat = out["si_hat"].float()
        mag_hat = torch.sqrt(sr_hat.pow(2) + si_hat.pow(2) + 1e-10)

        l_ri = F.mse_loss(sr_hat, sr_gt) + F.mse_loss(si_hat, si_gt)
        l_m = F.mse_loss(mag_hat, mag_gt)
        x_hat = out["x_hat"].float()
        c_f = c_2d.float()
        diff_n = (x_hat - c_f).pow(2).sum(dim=-1).sqrt()
        ref_n = c_f.pow(2).sum(dim=-1).sqrt().clamp_min(1e-6)
        l_t = (diff_n / ref_n).mean()

        # Eq. (11) regression pretraining weights [0.1, 0.1, 0.6] (normalized without external D_Phi)
        loss = 0.1 * l_ri + 0.1 * l_m + 0.6 * l_t

        l_guid = torch.zeros((), device=c_2d.device)
        if train_guidance:
            rms_c = c_f.pow(2).mean(dim=-1).sqrt()
            rms_n = (n_2d.float() - c_f).pow(2).mean(dim=-1).sqrt()
            snr_db = 20.0 * torch.log10((rms_c + 1e-8) / (rms_n + 1e-8))
            # 0: low noise [-1, inf), 1: medium [-4, -1), 2: high (-inf, -4)
            cls_t = torch.where(snr_db < -4.0, 2, torch.where(snr_db < -1.0, 1, 0)).long()
            l_guid = F.cross_entropy(out["guid_logits"].float(), cls_t)
            loss = loss + 0.1 * l_guid

        return {
            "loss": loss,
            "l_ri": l_ri.detach(),
            "l_m": l_m.detach(),
            "l_t": l_t.detach(),
            "l_guid": l_guid.detach(),
        }


def _resample_last_axis(
    x: np.ndarray, src_sfreq: float, dst_sfreq: float, target_len: Optional[int] = None
) -> np.ndarray:
    if abs(float(src_sfreq) - float(dst_sfreq)) < 1e-6:
        return np.asarray(x, dtype=np.float32)
    src_i = int(round(src_sfreq * 100))
    dst_i = int(round(dst_sfreq * 100))
    g = math.gcd(src_i, dst_i)
    out = resample_poly(np.asarray(x, dtype=np.float64), dst_i // g, src_i // g, axis=-1).astype(np.float32)
    if target_len is not None:
        if out.shape[-1] > target_len:
            out = out[..., :target_len]
        elif out.shape[-1] < target_len:
            out = np.pad(out, ((0, 0), (0, 0), (0, target_len - out.shape[-1])), mode="edge")
    return out


class MTGNetDenoiser(BaseDenoiser):
    """MTB-EEG plugin wrapper for MTGNet."""

    spatial = "single_channel"
    causal = False

    def __init__(
        self,
        model: Optional[MTGNet] = None,
        *,
        oracle_models: Optional[Dict[str, MTGNet]] = None,
        name: str = "MTGNet",
        device: str = "cuda",
        denoiser_sfreq: float = 256.0,
        window_size: int = 512,
        hop_size: int = 256,
        passband_hz: Optional[Tuple[float, float]] = None,
        batch_windows: int = 128,
    ) -> None:
        if model is None and not oracle_models:
            raise ValueError("Provide either model or oracle_models")
        self.name = name
        self.mode = "blind" if model is not None else "oracle_artifact"
        self.device = device
        self._model = model
        self._oracle_models = oracle_models or {}
        self.denoiser_sfreq = float(denoiser_sfreq)
        self.window_size = int(window_size)
        self.hop_size = int(hop_size)
        self.passband_hz = tuple(passband_hz) if passband_hz is not None else None
        self.batch_windows = int(batch_windows)

    def _select_model(self, artifact_type: Optional[str]) -> MTGNet:
        if self._model is not None:
            return self._model
        key = artifact_type if (artifact_type in self._oracle_models) else "EOG"
        return self._oracle_models[key]

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        del channel_names, task
        arr = np.asarray(x, dtype=np.float32)
        orig_len = arr.shape[-1]
        if self.passband_hz is not None:
            arr = apply_zero_phase_bandpass(
                arr, sfreq=float(sfreq), low_hz=self.passband_hz[0], high_hz=self.passband_hz[1]
            )
        work = _resample_last_axis(arr, float(sfreq), self.denoiser_sfreq)
        model = self._select_model(artifact_type).eval()
        dev = next(model.parameters()).device
        use_amp = dev.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        def _win_fn(flat_2d: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                inp = torch.from_numpy(np.ascontiguousarray(flat_2d, dtype=np.float32)).to(dev)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    out = model(inp)
                return out.float().cpu().numpy().astype(np.float32)

        out_work = overlap_add_1d(
            work,
            _win_fn,
            window_size=self.window_size,
            hop_size=self.hop_size,
            standardize=True,
            batch_windows=self.batch_windows,
        )
        out = _resample_last_axis(out_work, self.denoiser_sfreq, float(sfreq), target_len=orig_len)
        if self.passband_hz is not None:
            out = apply_zero_phase_bandpass(
                out, sfreq=float(sfreq), low_hz=self.passband_hz[0], high_hz=self.passband_hz[1]
            )
        return out.astype(np.float32)

    def count_parameters(self) -> Optional[int]:
        m = self._model or next(iter(self._oracle_models.values()))
        return int(sum(p.numel() for p in m.parameters()))
