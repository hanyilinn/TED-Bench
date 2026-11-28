"""Faithful PyTorch implementation of Diff-ADN (Diffusion-Guided Artifact Denoising Network).

Implemented strictly from:
  Mudasir Jamil, Muhammad Zulkifal Aziz, Binwen Huang, and Xiaojun Yu,
  "Diff-ADN: a diffusion-guided artifact denoising network with deterministic residual
  refinement for EEG", Journal of Neural Engineering, vol. 23, 056061, Oct. 2026.
  DOI: 10.1088/1741-2552/aeab36.

Key architectural & training fidelity:
  - Per-window mean/std normalization (Eq. 1) & continuous severity c = [t, 1 - t] (Eq. 2).
  - Learned blind SeverityEstimator (~37.3k params) predicting t in (0, 1) when SNR is unknown.
  - Stage I Hybrid Generator (~180k params): 4 parallel 24-ch branches (CNN with dilations
    {1,2,8,16} + SE + FiLM; 3-block Pre-LN Transformer d=64, h=4, ff=256, PReLU + FiLM;
    Multi-scale k={3,9,21}; Artifact-focused 1x1 + DWRes + SE) fused with learned scalar
    gates into residual h = y_tilde + Delta_G (Eq. 4).
  - Stage II Diffusion-Guided Residual Refinement (~42.7k params): shared 24-ch context encoder
    E_phi (k=15 + 5 DWRes blocks d={1,2,4,8,16} + SE after d=4 + FiLM) over
    [h(0), y_tilde(t), r(t), |r|(t)] -> 96-ch context -> refinement head R_eta (48-ch, d={1,4})
    and pointwise update gate Q_omega (2,353 params exact) -> x_hat = h + 0.02 * Q * R (Eq. 6).
  - Training-only 50-step cosine forward noising & min-SNR-5 velocity supervision (Eq. 7-10)
    detached from Stage I, with single-pass deterministic inference (zero reverse sampling).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F

from mtb_eeg.denoiser.base import BaseDenoiser, overlap_add_1d
from mtb_eeg.denoiser.denoflow import apply_zero_phase_bandpass


def _cosine_alpha_bar(num_steps: int = 50, s: float = 0.008) -> np.ndarray:
    steps = num_steps + 1
    x = np.linspace(0.0, num_steps, steps, dtype=np.float64)
    ac = np.cos(((x / num_steps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    betas = np.clip(1.0 - (ac[1:] / ac[:-1]), 1e-4, 0.999)
    alphas = 1.0 - betas
    return np.cumprod(alphas).astype(np.float32)


class _SEBlock1d(nn.Module):
    """Squeeze-and-Excitation block with reduction ratio 4."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=-1)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w)))).unsqueeze(-1)
        return x * w


class _DWResBlock1d(nn.Module):
    """Kernel-9 depthwise-separable residual block with PW x2 expansion (Fig. 1), GroupNorm(4), SiLU."""

    def __init__(self, channels: int, kernel_size: int = 9, dilation: int = 1, num_groups: int = 4, expand: int = 2) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        mid = int(channels * expand)
        g = min(num_groups, channels)
        while g > 1 and (channels % g != 0):
            g -= 1
        g_mid = min(num_groups, mid)
        while g_mid > 1 and (mid % g_mid != 0):
            g_mid -= 1
        self.dw = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation, groups=channels)
        self.gn1 = nn.GroupNorm(g, channels)
        self.pw1 = nn.Conv1d(channels, mid, kernel_size=1)
        self.gn2 = nn.GroupNorm(g_mid, mid)
        self.pw2 = nn.Conv1d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.dw(x)))
        h = F.silu(self.gn2(self.pw1(h)))
        h = self.pw2(h)
        return x + h


class _FiLM1d(nn.Module):
    """Feature-wise Linear Modulation (Eq. 3): F * (1 + tanh(gamma(c))) + tanh(beta(c))."""

    def __init__(self, channels: int, cond_dim: int = 2) -> None:
        super().__init__()
        self.gamma = nn.Linear(cond_dim, channels)
        self.beta = nn.Linear(cond_dim, channels)

    def forward(self, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        g = torch.tanh(self.gamma(cond)).unsqueeze(-1)
        b = torch.tanh(self.beta(cond)).unsqueeze(-1)
        return feat * (1.0 + g) + b


class _PreLNTransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer block (4 heads, d_model=64, d_ff=256, PReLU)."""

    def __init__(self, d_model: int = 64, nhead: int = 4, d_ff: int = 256) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.PReLU(d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        h2 = self.ln2(x)
        h2 = self.fc1(h2)
        h2 = self.act(h2.transpose(1, 2)).transpose(1, 2)
        return x + self.fc2(h2)


class SeverityEstimator(nn.Module):
    """Blind severity estimator predicting continuous t in (0, 1) directly from y_tilde (~37.3k params)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=15, stride=2, padding=7)
        self.gn1 = nn.GroupNorm(4, 16)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=11, stride=2, padding=5)
        self.gn2 = nn.GroupNorm(4, 32)
        self.mid_res = _DWResBlock1d(32, kernel_size=9, dilation=2)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4)
        self.gn3 = nn.GroupNorm(4, 64)
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, y_tilde: torch.Tensor) -> torch.Tensor:
        # y_tilde: [B, 1, T]
        h = F.silu(self.gn1(self.conv1(y_tilde)))
        h = F.silu(self.gn2(self.conv2(h)))
        h = self.mid_res(h)
        h = F.silu(self.gn3(self.conv3(h)))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return torch.sigmoid(self.head(pooled)).squeeze(-1)


class StageIHybridGenerator(nn.Module):
    """Stage I: Severity-conditioned 4-branch hybrid reconstruction (~180k params)."""

    def __init__(self, branch_ch: int = 24) -> None:
        super().__init__()
        c = int(branch_ch)
        # 1. CNN branch
        self.cnn_in = nn.Sequential(
            nn.Conv1d(1, c, kernel_size=11, padding=5),
            nn.SiLU(),
            nn.Conv1d(c, c, kernel_size=5, padding=2),
            nn.SiLU(),
        )
        self.cnn_b1 = _DWResBlock1d(c, kernel_size=9, dilation=1)
        self.cnn_b2 = _DWResBlock1d(c, kernel_size=9, dilation=2)
        self.cnn_se = _SEBlock1d(c, reduction=4)
        self.cnn_b3 = _DWResBlock1d(c, kernel_size=9, dilation=8)
        self.cnn_b4 = _DWResBlock1d(c, kernel_size=9, dilation=16)
        self.cnn_film = _FiLM1d(c, cond_dim=2)

        # 2. Transformer branch
        self.tf_in = nn.Conv1d(1, 64, kernel_size=2, stride=2)
        self.tf_blocks = nn.ModuleList([_PreLNTransformerBlock(64, nhead=4, d_ff=256) for _ in range(3)])
        self.tf_out = nn.ConvTranspose1d(64, c, kernel_size=2, stride=2)
        self.tf_film = _FiLM1d(c, cond_dim=2)

        # 3. Multi-scale branch: parallel kernels {3, 9, 21} -> 24 ch
        ms_c = c // 3
        self.ms_k3 = nn.Conv1d(1, ms_c, kernel_size=3, padding=1)
        self.ms_k9 = nn.Conv1d(1, ms_c, kernel_size=9, padding=4)
        self.ms_k21 = nn.Conv1d(1, c - 2 * ms_c, kernel_size=21, padding=10)
        self.ms_gn = nn.GroupNorm(4, c)

        # 4. Artifact-focused branch
        self.art_pw = nn.Conv1d(1, c, kernel_size=1)
        self.art_res = _DWResBlock1d(c, kernel_size=9, dilation=1)
        self.art_se = _SEBlock1d(c, reduction=4)

        # Learned scalar branch weights
        self.cnn_tf_logit = nn.Parameter(torch.tensor(0.0))
        self.art_weight_logit = nn.Parameter(torch.tensor(0.0))

        # Fusion & residual output
        self.fuse = nn.Sequential(
            nn.Conv1d(4 * c, c, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(c, 1, kernel_size=9, padding=4),
        )

    def forward(self, y_tilde: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # CNN branch
        fc = self.cnn_in(y_tilde)
        fc = self.cnn_b2(self.cnn_b1(fc))
        fc = self.cnn_se(fc)
        fc = self.cnn_b4(self.cnn_b3(fc))
        fc = self.cnn_film(fc, cond)

        # Transformer branch
        ft = self.tf_in(y_tilde).transpose(1, 2)  # [B, T/2, 64]
        for blk in self.tf_blocks:
            ft = blk(ft)
        ft = self.tf_out(ft.transpose(1, 2))
        if ft.shape[-1] != y_tilde.shape[-1]:
            ft = F.interpolate(ft, size=y_tilde.shape[-1], mode="linear", align_corners=False)
        ft = self.tf_film(ft, cond)

        # Multi-scale branch
        fm = torch.cat([self.ms_k3(y_tilde), self.ms_k9(y_tilde), self.ms_k21(y_tilde)], dim=1)
        fm = F.silu(self.ms_gn(fm))

        # Artifact-focused branch
        fa = self.art_se(self.art_res(F.silu(self.art_pw(y_tilde))))

        # Learned scalar weighting + 4-branch concatenation
        w_ct = torch.sigmoid(self.cnn_tf_logit)
        w_art = torch.sigmoid(self.art_weight_logit)
        feat = torch.cat([w_ct * fc, (1.0 - w_ct) * ft, fm, w_art * fa], dim=1)
        delta_g = self.fuse(feat)
        return y_tilde + delta_g


class StageIIContextEncoder(nn.Module):
    """Shared Stage-II diffusion-guided context encoder E_phi (~15.6k params)."""

    def __init__(self, channels: int = 24) -> None:
        super().__init__()
        c = int(channels)
        self.stem = nn.Conv1d(1, c, kernel_size=15, padding=7)
        self.b1 = _DWResBlock1d(c, kernel_size=9, dilation=1)
        self.b2 = _DWResBlock1d(c, kernel_size=9, dilation=2)
        self.b3 = _DWResBlock1d(c, kernel_size=9, dilation=4)
        self.se = _SEBlock1d(c, reduction=4)
        self.b4 = _DWResBlock1d(c, kernel_size=9, dilation=8)
        self.b5 = _DWResBlock1d(c, kernel_size=9, dilation=16)
        self.film = _FiLM1d(c, cond_dim=2)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        cond = torch.stack([t, 1.0 - t], dim=-1)
        h = F.silu(self.stem(x))
        h = self.b3(self.b2(self.b1(h)))
        h = self.se(h)
        h = self.b5(self.b4(h))
        return self.film(h, cond)


class DiffADN(nn.Module):
    """Complete Diff-ADN model (Stage I + Stage II + Blind Severity Estimator, ~260k params)."""

    def __init__(self, num_diff_steps: int = 50, refine_scale: float = 0.02) -> None:
        super().__init__()
        self.num_diff_steps = int(num_diff_steps)
        self.refine_scale = float(refine_scale)

        self.severity_estimator = SeverityEstimator()
        self.stage1 = StageIHybridGenerator(branch_ch=24)
        self.encoder = StageIIContextEncoder(channels=24)

        # Refinement head R_eta: 96 -> 48 -> DWRes(d=1, 4) -> k=7 -> 1 (~24.8k params)
        self.refine_head = nn.Sequential(
            nn.Conv1d(96, 48, kernel_size=1),
            nn.SiLU(),
            _DWResBlock1d(48, kernel_size=9, dilation=1),
            _DWResBlock1d(48, kernel_size=9, dilation=4),
            nn.Conv1d(48, 1, kernel_size=7, padding=3),
        )
        # Update gate Q_omega: exact 2,353 params (96*24 + 24 + 24*1 + 1 = 2353)
        self.update_gate = nn.Sequential(
            nn.Conv1d(96, 24, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(24, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        # Training-only velocity head (24 -> 1, k=3)
        self.velocity_head = nn.Conv1d(24, 1, kernel_size=3, padding=1)
        self.register_buffer("alpha_bar", torch.tensor(_cosine_alpha_bar(self.num_diff_steps), dtype=torch.float32))

    @staticmethod
    def _normalize(y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = y.mean(dim=-1, keepdim=True)
        sigma = torch.clamp(y.std(dim=-1, unbiased=False, keepdim=True), min=1e-6)
        return (y - mu) / sigma, mu, sigma

    def forward_stages(
        self,
        y: torch.Tensor,
        severity_t: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run full deterministic 2-stage inference on [B, T] or [B, 1, T]."""
        squeeze = y.ndim == 2
        if squeeze:
            y = y.unsqueeze(1)
        y_tilde, mu, sigma = self._normalize(y)

        t_hat = self.severity_estimator(y_tilde)
        t_use = t_hat if severity_t is None else severity_t.to(device=y.device, dtype=y.dtype).view(-1)
        cond = torch.stack([t_use, 1.0 - t_use], dim=-1)

        h = self.stage1(y_tilde, cond)
        r = y_tilde - h
        zeros_t = torch.zeros_like(t_use)
        f_ctx = torch.cat(
            [
                self.encoder(h, zeros_t),
                self.encoder(y_tilde, t_use),
                self.encoder(r, t_use),
                self.encoder(r.abs(), t_use),
            ],
            dim=1,
        )
        q_val = self.update_gate(f_ctx)
        r_val = self.refine_head(f_ctx)
        x_hat_n = h + self.refine_scale * q_val * r_val
        x_hat = x_hat_n * sigma + mu
        return {
            "x_hat": x_hat.squeeze(1) if squeeze else x_hat,
            "x_hat_n": x_hat_n,
            "h": h,
            "y_tilde": y_tilde,
            "mu": mu,
            "sigma": sigma,
            "t_hat": t_hat,
            "t_use": t_use,
        }

    def forward(self, y: torch.Tensor, severity_t: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.forward_stages(y, severity_t=severity_t)["x_hat"]

    @staticmethod
    def _pearson_corr_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pc = pred - pred.mean(dim=-1, keepdim=True)
        tc = target - target.mean(dim=-1, keepdim=True)
        num = (pc * tc).sum(dim=-1)
        den = torch.sqrt(pc.pow(2).sum(dim=-1).clamp_min(1e-8) * tc.pow(2).sum(dim=-1).clamp_min(1e-8))
        return (1.0 - num / den).mean()

    @staticmethod
    def _hf_ratio(y_tilde: torch.Tensor, sfreq: float = 256.0) -> torch.Tensor:
        spec = torch.fft.rfft(y_tilde.float(), dim=-1)
        pwr = spec.real.pow(2) + spec.imag.pow(2)
        freqs = torch.fft.rfftfreq(y_tilde.shape[-1], d=1.0 / sfreq, device=y_tilde.device)
        m_hf = (freqs >= 30.0) & (freqs <= 80.0)
        m_tot = (freqs >= 1.0) & (freqs <= 80.0)
        p_hf = pwr[..., m_hf].sum(dim=-1)
        p_tot = pwr[..., m_tot].sum(dim=-1)
        q = torch.clamp(p_hf / (0.35 * (p_tot + 1e-8)), 0.0, 1.0)
        return q.mean()

    def compute_training_loss(
        self,
        clean: torch.Tensor,
        noisy: torch.Tensor,
        *,
        sfreq: float = 256.0,
        is_emg: bool = False,
        use_gt_severity_for_stage1: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Official Diff-ADN Eq. (7)-(10) diffusion-guided training objective."""
        if clean.ndim == 2:
            clean = clean.unsqueeze(1)
        if noisy.ndim == 2:
            noisy = noisy.unsqueeze(1)

        # Estimate true SNR-derived severity t in [0, 1] from paired (clean, noisy) (Eq. 2)
        rms_c = clean.float().pow(2).mean(dim=(-2, -1)).sqrt()
        rms_n = (noisy - clean).float().pow(2).mean(dim=(-2, -1)).sqrt()
        snr_db = 20.0 * torch.log10((rms_c + 1e-8) / (rms_n + 1e-8))
        t_true = torch.clamp((2.0 - snr_db) / 9.0, 0.0, 1.0).to(noisy.dtype)

        # During training, use estimated severity 50% of the time (or always when blind) so estimator is coupled
        sev_in = t_true if use_gt_severity_for_stage1 else None
        out = self.forward_stages(noisy, severity_t=sev_in)
        x_hat_n = out["x_hat_n"]
        h = out["h"]
        y_tilde = out["y_tilde"]
        x_tilde = (clean - out["mu"]) / out["sigma"]

        # Diffusion-guided velocity supervision on detached Stage-I residual r* = x_tilde - h (Eq. 7-8)
        r_star = (x_tilde - h).detach()
        tau = torch.round(t_true.float() * (self.num_diff_steps - 1)).long().clamp(0, self.num_diff_steps - 1)
        ab = self.alpha_bar[tau].view(-1, 1, 1).to(r_star.dtype)
        eps = torch.randn_like(r_star)
        r_tau = ab.sqrt() * r_star + (1.0 - ab).clamp_min(1e-8).sqrt() * eps
        v_true = ab.sqrt() * eps - (1.0 - ab).clamp_min(1e-8).sqrt() * r_star
        v_pred = self.velocity_head(self.encoder(r_tau, t_true))

        snr_tau = ab / (1.0 - ab + 1e-8)
        w_tau = torch.clamp(snr_tau, max=5.0) / (snr_tau + 1e-8)
        l_vel = (w_tau * (v_pred - v_true).pow(2)).mean()

        l_l1 = F.l1_loss(x_hat_n, x_tilde)
        l_cc = self._pearson_corr_loss(x_hat_n, x_tilde)
        l_sev = F.mse_loss(out["t_hat"], t_true)
        q_hf = self._hf_ratio(y_tilde, sfreq=sfreq)

        loss = 0.45 * l_l1 + 0.75 * l_cc + 0.45 * (1.0 + 0.50 * q_hf) * l_vel + 0.10 * l_sev
        if is_emg:
            sev_mask = snr_db <= -3.0
            if sev_mask.any():
                l_cc_emg = self._pearson_corr_loss(x_hat_n[sev_mask], x_tilde[sev_mask])
                diff_n = (x_hat_n[sev_mask] - x_tilde[sev_mask]).pow(2).sum(dim=-1).sqrt()
                ref_n = x_tilde[sev_mask].pow(2).sum(dim=-1).sqrt().clamp_min(1e-6)
                l_rrmse_emg = (diff_n / ref_n).mean()
                loss = loss + 0.50 * l_cc_emg + 0.50 * l_rrmse_emg

        return {
            "loss": loss,
            "l1": l_l1.detach(),
            "cc": l_cc.detach(),
            "vel": l_vel.detach(),
            "sev": l_sev.detach(),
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


class DiffADNDenoiser(BaseDenoiser):
    """MTB-EEG plugin wrapper for Diff-ADN (supports both oracle-artifact and blind modes)."""

    spatial = "single_channel"
    causal = False

    def __init__(
        self,
        model: Optional[DiffADN] = None,
        *,
        oracle_models: Optional[Dict[str, DiffADN]] = None,
        name: str = "Diff_ADN",
        device: str = "cuda",
        denoiser_sfreq: float = 256.0,
        window_size: int = 512,
        hop_size: int = 256,
        passband_hz: Optional[Tuple[float, float]] = None,
        batch_windows: int = 512,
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

    def _select_model(self, artifact_type: Optional[str]) -> DiffADN:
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

        def _win_fn(flat_2d: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                inp = torch.from_numpy(np.ascontiguousarray(flat_2d, dtype=np.float32)).to(dev)
                out = model(inp)
                return out.float().cpu().numpy().astype(np.float32)

        # Diff-ADN performs internal mean/std normalization (Eq. 1)
        out_work = overlap_add_1d(
            work,
            _win_fn,
            window_size=self.window_size,
            hop_size=self.hop_size,
            standardize=False,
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
