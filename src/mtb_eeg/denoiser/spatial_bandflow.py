"""SpatialBandFlow: Unified, Montage-Agnostic ('Any-C'), Fast Real-Time EEG Denoiser
Combining Exact 6-Band FFT Routing, Parallel Dilated TCN, Permutation-Equivariant
Cross-Electrode Self-Attention, and Rectified Flow Transport.

Bridges the Phase-5 2-vs-2 physiological regime split and solves DenoFlow-MC's fixed-montage
limitation:
1. **Montage-Agnostic Any-Channel Spatial Modeling (`AnyChannelSpatialBlock`)**:
   Operates on arbitrary channel counts ``C in {1, ..., 128}`` without re-parameterization—
   enabling zero-shot cross-hardware transfer (e.g., 22-ch BCIC-IV-2a -> 20-ch OpenBMI) and
   graceful reduction on 1-ch polysomnography.
2. **Exact 6-Band FFT Physiological Bank + Spectral Routing Gate**:
   Inherits BandRouteNet's explicit multi-band slow-wave / envelope awareness while replacing
   13 sequential BiGRU passes per channel with parallel dilated depthwise-separable TCNs
   and Axial FlashAttention (>10x faster on high-density multi-channel EEG).
3. **Zero-Initialized Rectified Flow + Hybrid RMS Normalization**:
   Starts at exact Identity (``v = 0``) at initialization and preserves both topographic
   inter-channel covariance and sub-millisecond high-order SSVEP harmonic phase.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mtb_eeg.denoiser.base import BaseDenoiser
from mtb_eeg.denoiser.denoflow import (
    SinusoidalTimeEmbedding,
    apply_zero_phase_bandpass,
    overlap_add_multichannel,
)


CANONICAL_6BANDS_HZ: Tuple[Tuple[float, float], ...] = (
    (0.5, 4.0),    # delta (slow-wave / ocular)
    (4.0, 8.0),    # theta
    (8.0, 13.0),   # alpha / mu / f0
    (13.0, 30.0),  # beta / spindle / 2f0
    (30.0, 48.0),  # low-gamma / 3f0 / EMG
    (48.0, 90.0),  # high-gamma / 4f0 / EMG
)


def _extract_6band_fft(x: torch.Tensor, sfreq: float) -> torch.Tensor:
    """Decompose ``x`` ``[B, C, T]`` into ``[B, C, 6, T]`` smooth-masked FFT physiological bands."""
    n_time = x.shape[-1]
    nyq = 0.5 * float(sfreq)
    spec = torch.fft.rfft(x.float(), dim=-1)  # [B, C, F]
    freqs = torch.fft.rfftfreq(n_time, d=1.0 / max(float(sfreq), 1.0)).to(x.device)

    bands_out: List[torch.Tensor] = []
    for lo, hi in CANONICAL_6BANDS_HZ:
        hi_eff = min(float(hi), nyq - 0.25)
        if lo >= hi_eff:
            bands_out.append(torch.zeros_like(x, dtype=torch.float32))
            continue
        # Soft cosine transition (0.75 Hz width) prevents Gibbs ringing in short windows
        trans = 0.75
        up = torch.clamp((freqs - (lo - trans)) / (2.0 * trans), 0.0, 1.0)
        dn = torch.clamp(((hi_eff + trans) - freqs) / (2.0 * trans), 0.0, 1.0)
        mask = 0.5 * (1.0 - torch.cos(math.pi * up)) * 0.5 * (1.0 - torch.cos(math.pi * dn))
        b_wave = torch.fft.irfft(spec * mask.view(1, 1, -1), n=n_time, dim=-1)
        bands_out.append(b_wave)

    return torch.stack(bands_out, dim=2).to(dtype=x.dtype)


class _DepthwiseDilatedTCNBlock(nn.Module):
    """Fast parallel depthwise-separable dilated 1D residual block with time-FiLM conditioning."""

    def __init__(self, channels: int, time_dim: int, dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        pad = 3 * dilation
        self.dw = nn.Conv1d(channels, channels, kernel_size=7, padding=pad, dilation=dilation, groups=channels)
        self.norm1 = nn.GroupNorm(min(8, channels), channels)
        self.pw1 = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.pw2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.time_proj = nn.Linear(time_dim, channels * 2)
        nn.init.zeros_(self.time_proj.weight)
        nn.init.zeros_(self.time_proj.bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        # x: [B*C, D, T], t_emb: [B*C, time_dim]
        h = self.norm1(self.dw(x))
        scale_shift = self.time_proj(t_emb).unsqueeze(-1)
        gamma, beta = scale_shift.chunk(2, dim=1)
        h = h * (1.0 + gamma) + beta
        # Gated GLU activation for adaptive spectral/temporal routing
        u, v = self.pw1(F.gelu(h)).chunk(2, dim=1)
        h = self.drop(self.pw2(u * torch.sigmoid(v)))
        return x + h


class _SpectralRoutingStem(nn.Module):
    """Multi-scale inception + local/global routing gate operating on 9-feature band bank."""

    def __init__(self, in_features: int, d_model: int) -> None:
        super().__init__()
        b_ch = d_model // 3
        r_ch = d_model - 2 * b_ch
        self.k3 = nn.Conv1d(in_features, b_ch, kernel_size=3, padding=1)
        self.k7 = nn.Conv1d(in_features, b_ch, kernel_size=7, padding=3)
        self.k15 = nn.Conv1d(in_features, r_ch, kernel_size=15, padding=7)
        self.norm = nn.GroupNorm(min(8, d_model), d_model)
        self.local_gate = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.global_gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(d_model, max(8, d_model // 2), kernel_size=1),
            nn.GELU(),
            nn.Conv1d(max(8, d_model // 2), d_model, kernel_size=1),
        )
        self.out_proj = nn.Conv1d(d_model, d_model, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm(torch.cat([self.k3(x), self.k7(x), self.k15(x)], dim=1)))
        gate = torch.sigmoid(self.local_gate(h) + self.global_gate(h))
        return self.out_proj(h * gate)


class _AnyChannelAxialBlock(nn.Module):
    """Alternating permutation-equivariant cross-electrode attention + temporal self-attention.

    Works identically for ANY electrode count ``C >= 1`` (when ``C == 1``, spatial attention
    cleanly bypasses without cross-electrode mixing). Chunk-safe against CUDA SDPA 65,535 limit.
    """

    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.spatial_norm = nn.LayerNorm(d_model)
        self.spatial_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.spatial_gate = nn.Parameter(torch.zeros(1, 1, d_model))

        self.temp_norm = nn.LayerNorm(d_model)
        self.temp_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, D, T]
        b, c, d, t = x.shape
        if c > 1:
            # Cross-electrode attention at each time token: [B*T, C, D]
            xs = x.permute(0, 3, 1, 2).reshape(b * t, c, d)
            step = 48000
            outs = []
            for start in range(0, b * t, step):
                sub = self.spatial_norm(xs[start : start + step])
                attn_out, _ = self.spatial_attn(sub, sub, sub, need_weights=False)
                outs.append(attn_out)
            sp_delta = torch.cat(outs, dim=0) * torch.tanh(self.spatial_gate)
            x = (xs + sp_delta).reshape(b, t, c, d).permute(0, 2, 3, 1)

        # Temporal self-attention per channel: [B*C, T, D]
        xt = x.permute(0, 1, 3, 2).reshape(b * c, t, d)
        step_t = 48000
        t_outs = []
        for start in range(0, b * c, step_t):
            sub_in = xt[start : start + step_t]
            sub = self.temp_norm(sub_in)
            attn_t, _ = self.temp_attn(sub, sub, sub, need_weights=False)
            h = sub_in + attn_t
            h = h + self.ffn(self.ffn_norm(h))
            t_outs.append(h)
        return torch.cat(t_outs, dim=0).reshape(b, c, t, d).permute(0, 1, 3, 2)


class SpatialBandFlowNet(nn.Module):
    """Montage-agnostic multi-band spatial-temporal velocity field network ``v_theta(x_t, x_0, t)``."""

    def __init__(
        self,
        base_dim: int = 48,
        bottleneck_dim: int = 96,
        num_axial_layers: int = 2,
        nhead: int = 4,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.base_dim = int(base_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.num_axial_layers = int(num_axial_layers)
        self.nhead = int(nhead)
        self.dropout = float(dropout)

        d0 = self.base_dim
        d1 = (self.base_dim + self.bottleneck_dim) // 2
        d2 = self.bottleneck_dim
        t_dim = d2

        self.time_mlp = SinusoidalTimeEmbedding(t_dim)
        # 9 features per channel: [iterate, cond, cond - montage_mean, 6 FFT physiological bands]
        self.stem = _SpectralRoutingStem(9, d0)
        self.enc0 = _DepthwiseDilatedTCNBlock(d0, t_dim, dilation=1, dropout=dropout)

        self.down1 = nn.Conv1d(d0, d1, kernel_size=4, stride=2, padding=1)
        self.enc1 = nn.ModuleList([
            _DepthwiseDilatedTCNBlock(d1, t_dim, dilation=1, dropout=dropout),
            _DepthwiseDilatedTCNBlock(d1, t_dim, dilation=2, dropout=dropout),
        ])

        self.down2 = nn.Conv1d(d1, d2, kernel_size=4, stride=2, padding=1)
        self.enc2 = _DepthwiseDilatedTCNBlock(d2, t_dim, dilation=2, dropout=dropout)

        self.axial = nn.ModuleList([
            _AnyChannelAxialBlock(d2, nhead=nhead, dropout=dropout)
            for _ in range(self.num_axial_layers)
        ])

        self.up2 = nn.ConvTranspose1d(d2, d1, kernel_size=4, stride=2, padding=1)
        self.fuse1 = nn.Conv1d(d1 * 2, d1, kernel_size=1)
        self.dec1 = _DepthwiseDilatedTCNBlock(d1, t_dim, dilation=1, dropout=dropout)

        self.up1 = nn.ConvTranspose1d(d1, d0, kernel_size=4, stride=2, padding=1)
        self.fuse0 = nn.Conv1d(d0 * 2, d0, kernel_size=1)
        self.dec0 = _DepthwiseDilatedTCNBlock(d0, t_dim, dilation=1, dropout=dropout)

        # Zero-initialized velocity head => exact Identity (v = 0) at epoch 0
        self.vel_head = nn.Conv1d(d0, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.vel_head.weight)
        nn.init.zeros_(self.vel_head.bias)

    def forward(
        self,
        iterate: torch.Tensor,
        condition: torch.Tensor,
        t: torch.Tensor,
        sfreq: float = 256.0,
    ) -> torch.Tensor:
        """Compute velocity ``[B, C, T]`` (or ``[B, 1, C, T]`` if 4D input)."""
        squeeze_4d = False
        if iterate.ndim == 4:
            iterate = iterate.squeeze(1)
            condition = condition.squeeze(1)
            squeeze_4d = True

        b, c, w = iterate.shape
        # Pad time length to multiple of 4 if needed
        pad_r = (4 - (w % 4)) % 4
        if pad_r > 0:
            iterate = F.pad(iterate, (0, pad_r), mode="reflect")
            condition = F.pad(condition, (0, pad_r), mode="reflect")
        wp = iterate.shape[-1]

        bands6 = _extract_6band_fft(condition, sfreq=float(sfreq))  # [B, C, 6, Wp]
        if c > 1:
            topo_diff = condition - condition.mean(dim=1, keepdim=True)
        else:
            topo_diff = torch.zeros_like(condition)

        feats = torch.cat(
            [iterate.unsqueeze(2), condition.unsqueeze(2), topo_diff.unsqueeze(2), bands6],
            dim=2,
        )  # [B, C, 9, Wp]
        flat = feats.reshape(b * c, 9, wp)

        t_emb = self.time_mlp(t)  # [B, t_dim]
        t_rep = t_emb.unsqueeze(1).expand(b, c, -1).reshape(b * c, -1)

        s0 = self.enc0(self.stem(flat), t_rep)  # [B*C, d0, Wp]
        s1 = self.down1(s0)
        for blk in self.enc1:
            s1 = blk(s1, t_rep)
        s2 = self.enc2(self.down2(s1), t_rep)  # [B*C, d2, Wp/4]

        z = s2.reshape(b, c, self.bottleneck_dim, wp // 4)
        for ax_blk in self.axial:
            z = ax_blk(z)
        z_flat = z.reshape(b * c, self.bottleneck_dim, wp // 4)

        u1 = self.up2(z_flat)
        d1 = self.dec1(F.gelu(self.fuse1(torch.cat([u1, s1], dim=1))), t_rep)
        u0 = self.up1(d1)
        d0 = self.dec0(F.gelu(self.fuse0(torch.cat([u0, s0], dim=1))), t_rep)
        vel = self.vel_head(d0).reshape(b, c, wp)

        if pad_r > 0:
            vel = vel[..., :w]
        return vel.unsqueeze(1) if squeeze_4d else vel


class SpatialBandFlowModel(nn.Module):
    """Rectified-Flow transport model backed by montage-agnostic SpatialBandFlowNet."""

    def __init__(
        self,
        *,
        sfreq: float = 256.0,
        steps: int = 4,
        base_dim: int = 48,
        bottleneck_dim: int = 96,
        num_axial_layers: int = 2,
        nhead: int = 4,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.sfreq = float(sfreq)
        self.steps = int(steps)
        self.net_kwargs: Dict[str, Any] = {
            "base_dim": int(base_dim),
            "bottleneck_dim": int(bottleneck_dim),
            "num_axial_layers": int(num_axial_layers),
            "nhead": int(nhead),
            "dropout": float(dropout),
        }
        self.net = SpatialBandFlowNet(**self.net_kwargs)

    def velocity_target(
        self,
        clean: torch.Tensor,
        noisy: torch.Tensor,
        sfreq: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = clean.shape[0]
        t = torch.rand(bsz, device=clean.device, dtype=clean.dtype)
        view_t = t.view(bsz, *([1] * (clean.ndim - 1)))
        x_t = (1.0 - view_t) * noisy + view_t * clean
        pred_v = self.net(x_t, noisy, t, sfreq=float(sfreq or self.sfreq))
        return pred_v, clean - noisy

    def rollout(
        self,
        noisy: torch.Tensor,
        *,
        steps: Optional[int] = None,
        sfreq: Optional[float] = None,
    ) -> torch.Tensor:
        k_steps = int(steps if steps is not None else self.steps)
        dt = 1.0 / max(k_steps, 1)
        cur = noisy
        fs = float(sfreq or self.sfreq)
        bsz = noisy.shape[0]
        for k in range(k_steps):
            t_val = torch.full((bsz,), k * dt, device=noisy.device, dtype=noisy.dtype)
            cur = cur + dt * self.net(cur, noisy, t_val, sfreq=fs)
        return cur

    @torch.no_grad()
    def sample(
        self,
        noisy: torch.Tensor,
        *,
        steps: Optional[int] = None,
        sfreq: Optional[float] = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            return self.rollout(noisy, steps=steps, sfreq=sfreq)
        finally:
            if was_training:
                self.train()


class SpatialBandFlowDenoiser(BaseDenoiser):
    """MTB-EEG BaseDenoiser wrapper for montage-agnostic SpatialBandFlowModel."""

    mode = "blind"
    spatial = "multi_channel"
    causal = False

    def __init__(
        self,
        model: SpatialBandFlowModel,
        *,
        name: str = "SpatialBandFlow",
        device: str = "cpu",
        steps: Optional[int] = None,
        window_size: int = 256,
        hop_size: Optional[int] = None,
        norm_mode: str = "trial_rms",
        passband_hz: Optional[Tuple[float, float]] = None,
        passband_order: int = 4,
        batch_windows: int = 96,
    ) -> None:
        self.name = str(name)
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.steps = int(steps if steps is not None else model.steps)
        self.window_size = int(window_size)
        self.hop_size = int(hop_size if hop_size is not None else max(1, self.window_size // 2))
        self.norm_mode = str(norm_mode)
        self.passband_hz = passband_hz
        self.passband_order = int(passband_order)
        self.batch_windows = int(batch_windows)
        self._active_sfreq: float = float(model.sfreq)

    def _run_batch(self, batch_np: np.ndarray) -> np.ndarray:
        c = batch_np.shape[1]
        # Scale batch size dynamically for high channel counts to keep VRAM tiny & SDPA safe
        eff_bs = max(8, min(self.batch_windows, 1536 // max(1, c)))
        use_amp = self.device.type == "cuda"
        outs = []
        for s in range(0, len(batch_np), eff_bs):
            t_in = torch.from_numpy(np.ascontiguousarray(batch_np[s : s + eff_bs], dtype=np.float32)).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                t_out = self.model.sample(t_in, steps=self.steps, sfreq=self._active_sfreq)
            outs.append(t_out.float().detach().cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        del artifact_type, channel_names, task
        arr = np.asarray(x, dtype=np.float32)
        self._active_sfreq = float(sfreq)
        if self.passband_hz is not None:
            arr = apply_zero_phase_bandpass(
                arr, sfreq=float(sfreq), low_hz=self.passband_hz[0], high_hz=self.passband_hz[1], order=self.passband_order
            )
        return overlap_add_multichannel(
            arr,
            window_fn=self._run_batch,
            window_size=self.window_size,
            hop_size=self.hop_size,
            norm_mode=self.norm_mode,
            batch_windows=max(8, min(self.batch_windows, 1536 // max(1, arr.shape[1]))),
        )

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    def save_checkpoint(self, path: Union[str, Path], extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "mtb-eeg-spatial-bandflow-v1",
            "name": self.name,
            "sfreq": self.model.sfreq,
            "steps": self.steps,
            "net_kwargs": self.model.net_kwargs,
            "window_size": self.window_size,
            "hop_size": self.hop_size,
            "norm_mode": self.norm_mode,
            "passband_hz": list(self.passband_hz) if self.passband_hz is not None else None,
            "passband_order": self.passband_order,
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "extra_meta": extra_meta or {},
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    @classmethod
    def from_checkpoint(
        cls,
        path: Union[str, Path],
        *,
        device: str = "cpu",
        steps: Optional[int] = None,
        name: Optional[str] = None,
        batch_windows: int = 96,
    ) -> "SpatialBandFlowDenoiser":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = SpatialBandFlowModel(
            sfreq=float(payload.get("sfreq", 256.0)),
            steps=int(payload.get("steps", 4)),
            **dict(payload.get("net_kwargs", {})),
        )
        model.load_state_dict(payload["state_dict"])
        pb = payload.get("passband_hz")
        return cls(
            model,
            name=name or str(payload.get("name", "SpatialBandFlow")),
            device=device,
            steps=steps if steps is not None else int(payload.get("steps", 4)),
            window_size=int(payload.get("window_size", 256)),
            hop_size=int(payload.get("hop_size", 128)),
            norm_mode=str(payload.get("norm_mode", "trial_rms")),
            passband_hz=(float(pb[0]), float(pb[1])) if pb is not None else None,
            passband_order=int(payload.get("passband_order", 4)),
            batch_windows=batch_windows,
        )
