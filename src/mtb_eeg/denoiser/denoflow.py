"""Multi-channel blind Rectified-Flow EEG denoiser with phase-preserving complex-spectral supervision.

First-principles adaptation of DenoFlow (He, Wang & Wu, "DenoFlow: Flow Matching for
SSVEP Denoising under Recorded Physiological Artifacts", Knowledge-Based Systems, 2027;
https://github.com/wzwvv/DenoFlow) generalized into the MTB-EEG plugin framework:

Key architectural & objective principles:
1. **Rectified Flow Residual Transport** (`RectifiedFlowDenoiser`): learns a straight-path
   velocity field ``v_theta(x_t, x_noisy, t)`` from noisy observation to clean EEG with
   K-step Euler integration. Zero-initialized output projection makes the model start at
   exact Identity (``v = 0``), naturally protecting clean EEG.
2. **Factorized Spatial-Temporal Multi-Channel Field Network** (`MultiChannelFieldNet`):
   processes all ``C`` electrodes jointly (preserving cross-channel spatial coherence of
   task EEG vs. focal/dipolar artifacts), uses batch-independent GroupNorm (eliminating
   cross-subject BatchNorm drift and flow-path statistic mismatch), injects sinusoidal
   time embeddings at every scale, and preserves a full-resolution per-channel skip path
   for sub-millisecond phase fidelity.
3. **Label-Free Frequency-Balanced Complex-Spectral Loss**
   (`frequency_balanced_complex_spectral_loss`): extends DenoFlow's complex-spectrum
   phase-preservation insight to a strictly label-free multi-band formulation that
   normalizes complex FFT error within each physiological sub-band, preventing Parseval's
   1/f bias from erasing high-frequency SSVEP harmonics (2f0/3f0/4f0) or beta/spindle
   activity without using any class labels.
4. **Trial-Global RMS Normalization + Optional Passband Front-End** (`DenoFlowDenoiser`):
   removes out-of-band drift before scaling and normalizes by a single scalar RMS across
   ``(C, W)`` per window so inter-channel amplitude ratios remain intact.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import signal
import torch
import torch.nn as nn
import torch.nn.functional as F

from mtb_eeg.denoiser.base import BaseDenoiser, _crossfade_weight, _window_starts


SSVEP_COMPLEX_BANDS_HZ: Tuple[Tuple[float, float], ...] = (
    (6.0, 16.0),
    (16.0, 32.0),
    (32.0, 48.0),
    (48.0, 80.0),
)

MI_COMPLEX_BANDS_HZ: Tuple[Tuple[float, float], ...] = (
    (4.0, 8.0),
    (8.0, 14.0),
    (14.0, 30.0),
    (30.0, 45.0),
)

SLEEP_COMPLEX_BANDS_HZ: Tuple[Tuple[float, float], ...] = (
    (0.5, 4.0),
    (4.0, 8.0),
    (8.0, 12.0),
    (12.0, 16.0),
    (16.0, 30.0),
)


def _group_count(num_channels: int, max_groups: int = 8) -> int:
    g = min(max_groups, num_channels)
    while g > 1 and (num_channels % g != 0):
        g -= 1
    return max(1, g)


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal flow-time embedding projected through a 2-layer SiLU MLP."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().view(-1, 1) * freqs.view(1, -1)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            pad = torch.zeros(emb.shape[0], self.dim - emb.shape[-1], device=t.device, dtype=emb.dtype)
            emb = torch.cat([emb, pad], dim=-1)
        return self.mlp(emb)


class _TemporalTransformerBottleneck(nn.Module):
    """Pre-LN Transformer encoder operating along the compressed temporal axis."""

    def __init__(
        self,
        d_model: int,
        num_layers: int = 4,
        nhead: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        while nhead > 1 and (d_model % nhead != 0):
            nhead -= 1
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        return self.norm(self.encoder(seq))


class MultiChannelFieldNet(nn.Module):
    """Factorized spatial-temporal UNet + Transformer velocity field network.

    Takes ``(iterate, condition, t)`` where ``iterate`` and ``condition`` have shape
    ``(B, 1, C, T)`` and returns a velocity field of shape ``(B, 1, C, T)``.

    Design differences from DenoFlow's original ``ConditionalFieldNet``:
    - Adds a per-channel temporal stem before spatial collapse AND a full-resolution
      per-channel skip connection before the final velocity projection so high-frequency
      narrowband harmonics and phase are never attenuated by bottleneck resampling.
    - Uses ``GroupNorm`` everywhere (batch-size invariant, zero train/eval stat drift across
      flow times ``t`` and unseen subjects).
    - Zero-initializes the final velocity head so epoch 0 starts at exact Identity.
    """

    def __init__(
        self,
        n_channels: int,
        window_size: int = 256,
        pre_channels: int = 16,
        base_channels: int = 48,
        temporal_kernel: int = 16,
        temporal_layers: int = 2,
        num_transformer_layers: int = 4,
        nhead: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if temporal_kernel % 2 != 0:
            raise ValueError(f"temporal_kernel must be even, got {temporal_kernel}")
        self.n_channels = int(n_channels)
        self.window_size = int(window_size)
        self.pre_channels = int(pre_channels)
        self.base_channels = int(base_channels)
        self.temporal_kernel = int(temporal_kernel)
        self.n_tp = int(temporal_layers)

        kt = self.temporal_kernel
        pt = (kt - 2) // 2  # stride-2 halves time axis cleanly

        c_pre = self.pre_channels
        c1 = self.base_channels
        chans = [c1 * (2 ** i) for i in range(self.n_tp + 1)]
        self.chans = chans

        def _block(conv: nn.Module, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                conv,
                nn.GroupNorm(_group_count(out_ch), out_ch),
                nn.PReLU(out_ch),
                nn.Dropout(dropout),
            )

        # Stage 0: Per-channel temporal stem before spatial collapse (preserves C axis)
        self.pre_temporal = _block(
            nn.Conv2d(2, c_pre, kernel_size=(1, 15), stride=(1, 1), padding=(0, 7)),
            c_pre,
        )

        # Stage 1: Spatial mixing across all C electrodes -> (B, c1, 1, T)
        self.spatial_down = _block(
            nn.Conv2d(c_pre, c1, kernel_size=(self.n_channels, 1), stride=(self.n_channels, 1)),
            c1,
        )

        # Stage 2: Temporal downsampling pyramid
        self.temporal_down = nn.ModuleList([
            _block(
                nn.Conv2d(chans[i], chans[i + 1], kernel_size=(1, kt), stride=(1, 2), padding=(0, pt)),
                chans[i + 1],
            )
            for i in range(self.n_tp)
        ])

        lengths = [self.window_size]
        for _ in range(self.n_tp):
            lengths.append((lengths[-1] + 2 * pt - kt) // 2 + 1)
        self.lengths = lengths

        # Bottleneck Transformer + multi-scale time injection (zero-init)
        emb_dim = chans[-1]
        self.bottleneck = _TemporalTransformerBottleneck(
            d_model=emb_dim,
            num_layers=num_transformer_layers,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.time_embedding = SinusoidalTimeEmbedding(emb_dim)
        self.time_pre = nn.Linear(emb_dim, c_pre)
        self.time_spatial = nn.Linear(emb_dim, c1)
        self.time_enc = nn.ModuleList([nn.Linear(emb_dim, chans[i + 1]) for i in range(self.n_tp)])
        self.time_dec = nn.ModuleList([nn.Linear(emb_dim, chans[self.n_tp - j - 1]) for j in range(self.n_tp)])
        self.time_spatial_up = nn.Linear(emb_dim, c1)
        for proj in (self.time_pre, self.time_spatial, self.time_spatial_up, *self.time_enc, *self.time_dec):
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

        # Stage 3: Temporal upsampling decoder with concat skips
        ups: List[nn.Module] = []
        for j in range(self.n_tp):
            lo, hi = self.n_tp - j - 1, self.n_tp - j
            op = lengths[lo] - 2 * lengths[hi]
            ups.append(
                _block(
                    nn.ConvTranspose2d(
                        2 * chans[hi],
                        chans[lo],
                        kernel_size=(1, kt),
                        stride=(1, 2),
                        padding=(0, pt),
                        output_padding=(0, op),
                    ),
                    chans[lo],
                )
            )
        self.temporal_up = nn.ModuleList(ups)

        # Stage 4: Spatial restoration -> (B, c1, C, T)
        self.spatial_up = _block(
            nn.ConvTranspose2d(
                2 * c1,
                c1,
                kernel_size=(self.n_channels, 1),
                stride=(self.n_channels, 1),
            ),
            c1,
        )

        # Stage 5: Full-resolution per-channel skip fusion -> exact velocity field
        self.post_refine = _block(
            nn.Conv2d(c1 + c_pre, c1, kernel_size=(1, 7), stride=(1, 1), padding=(0, 3)),
            c1,
        )
        self.final_conv = nn.Conv2d(c1, 1, kernel_size=(1, 1), stride=(1, 1))
        # Exact identity initialization: v_theta(x, cond, t) = 0 at step 0
        nn.init.zeros_(self.final_conv.weight)
        nn.init.zeros_(self.final_conv.bias)

    @staticmethod
    def _align_time(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t = min(a.shape[-1], b.shape[-1])
        return a[..., :t], b[..., :t]

    def forward(self, iterate: torch.Tensor, condition: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = torch.cat([iterate, condition], dim=1)  # (B, 2, C, T)
        te = self.time_embedding(t)  # (B, emb_dim)

        def _bias(proj: nn.Linear) -> torch.Tensor:
            return proj(te).view(te.shape[0], -1, 1, 1)

        h_pre = self.pre_temporal(x) + _bias(self.time_pre)  # (B, c_pre, C, T)
        h = self.spatial_down(h_pre) + _bias(self.time_spatial)  # (B, c1, 1, T)

        skips = [h]
        for i, layer in enumerate(self.temporal_down):
            h = layer(h) + _bias(self.time_enc[i])
            skips.append(h)

        seq = h.squeeze(2).permute(0, 2, 1)  # (B, T_b, emb_dim)
        seq = seq + te.unsqueeze(1)
        h = self.bottleneck(seq).permute(0, 2, 1).unsqueeze(2)  # (B, emb_dim, 1, T_b)

        for j, layer in enumerate(self.temporal_up):
            level = self.n_tp - j
            h_a, s_a = self._align_time(h, skips[level])
            h = layer(torch.cat([h_a, s_a], dim=1)) + _bias(self.time_dec[j])

        h_a, s0 = self._align_time(h, skips[0])
        h = self.spatial_up(torch.cat([h_a, s0], dim=1)) + _bias(self.time_spatial_up)  # (B, c1, C, T)
        h_a, pre_a = self._align_time(h, h_pre)
        h = self.post_refine(torch.cat([h_a, pre_a], dim=1))
        out = self.final_conv(h)
        if out.shape[-1] != iterate.shape[-1]:
            out = F.interpolate(out, size=(iterate.shape[-2], iterate.shape[-1]), mode="bilinear", align_corners=False)
        return out


class RectifiedFlowDenoiser(nn.Module):
    """Straight-path rectified flow denoiser conditioned on the noisy observation.

    Training:
        t ~ U(0, 1), x_t = (1 - t) * noisy + t * clean, target velocity v* = clean - noisy.
    Inference:
        K-step Euler integration starting from ``x_0 = noisy``.
    """

    def __init__(
        self,
        n_channels: int,
        window_size: int = 256,
        steps: int = 4,
        **net_kwargs: Any,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.window_size = int(window_size)
        self.steps = int(steps)
        self.net_kwargs = dict(net_kwargs)
        self.net = MultiChannelFieldNet(
            n_channels=self.n_channels,
            window_size=self.window_size,
            **net_kwargs,
        )

    def velocity_target(self, clean: torch.Tensor, noisy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.rand(clean.shape[0], device=clean.device, dtype=clean.dtype)
        view = (-1,) + (1,) * (clean.dim() - 1)
        x_t = (1.0 - t.view(view)) * noisy + t.view(view) * clean
        pred_v = self.net(x_t, noisy, t)
        target_v = clean - noisy
        return pred_v, target_v

    def rollout(self, noisy: torch.Tensor, steps: Optional[int] = None) -> torch.Tensor:
        """Differentiable K-step Euler integration for trajectory & spectral losses."""
        k_steps = int(steps or self.steps)
        x = noisy
        for idx in range(k_steps):
            t = torch.full((noisy.shape[0],), idx / float(k_steps), device=noisy.device, dtype=noisy.dtype)
            x = x + self.net(x, noisy, t) / float(k_steps)
        return x

    @torch.no_grad()
    def sample(self, noisy: torch.Tensor, steps: Optional[int] = None) -> torch.Tensor:
        return self.rollout(noisy, steps=steps)

    def forward(self, noisy: torch.Tensor, steps: Optional[int] = None) -> torch.Tensor:
        return self.sample(noisy, steps=steps)


def frequency_balanced_complex_spectral_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    sfreq: float,
    bands_hz: Sequence[Tuple[float, float]] = SSVEP_COMPLEX_BANDS_HZ,
    band_weights: Optional[Sequence[float]] = None,
    oob_weight: float = 0.15,
    energy_floor_ratio: float = 1e-3,
) -> torch.Tensor:
    """Label-free frequency-balanced complex-spectrum reconstruction loss.

    Computes complex squared error ``(Re(P-T))^2 + (Im(P-T))^2`` (preserving exact phase
    without ``abs()`` singularities) normalized per sub-band by that sub-band's target
    spectral energy. Normalizing per band counteracts EEG's 1/f power decay so higher
    harmonics (e.g. 2f0/3f0/4f0 in SSVEP, beta/spindle in MI/Sleep) receive gradient
    weight comparable to the fundamental/low-frequency band without needing class labels.

    Args:
        pred: Predicted EEG tensor ``(B, 1, C, T)`` or ``(B, C, T)``.
        target: Clean reference EEG tensor with matching shape.
        sfreq: Sampling frequency in Hz.
        bands_hz: Sequence of ``(low_hz, high_hz)`` passband intervals to balance.
        band_weights: Optional positive weights per band (defaults to uniform).
        oob_weight: Weight for out-of-band residual complex error (normalized by total energy).
        energy_floor_ratio: Floor for per-band denominator as fraction of total target energy.
    """
    if pred.ndim == 4:
        pred = pred.squeeze(1)
        target = target.squeeze(1)

    n_time = target.shape[-1]
    pred_fft = torch.fft.rfft(pred.float(), dim=-1)
    true_fft = torch.fft.rfft(target.float(), dim=-1)
    freqs = torch.fft.rfftfreq(n_time, d=1.0 / float(sfreq)).to(target.device)

    diff = pred_fft - true_fft
    err_sq = diff.real.pow(2) + diff.imag.pow(2)  # (B, C, F)
    true_pow = true_fft.real.pow(2) + true_fft.imag.pow(2)  # (B, C, F)
    total_energy = true_pow.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)  # (B, 1, 1)

    if band_weights is None:
        weights = [1.0] * len(bands_hz)
    else:
        weights = [float(w) for w in band_weights]
    w_sum = sum(weights) + 1e-8

    in_band_mask = torch.zeros_like(freqs, dtype=torch.bool)
    band_loss = torch.zeros((), device=target.device, dtype=torch.float32)

    for (lo, hi), w in zip(bands_hz, weights):
        mask = (freqs >= float(lo)) & (freqs <= float(hi))
        if not bool(mask.any()):
            continue
        in_band_mask |= mask
        band_err = err_sq[..., mask].mean(dim=(-2, -1), keepdim=True)
        band_ref = true_pow[..., mask].mean(dim=(-2, -1), keepdim=True)
        denom = torch.maximum(band_ref, total_energy * float(energy_floor_ratio)).clamp_min(1e-8)
        band_loss = band_loss + (w / w_sum) * (band_err / denom).mean()

    if oob_weight > 0.0 and bool((~in_band_mask).any()):
        oob_mask = ~in_band_mask
        oob_err = err_sq[..., oob_mask].mean(dim=(-2, -1), keepdim=True)
        band_loss = band_loss + float(oob_weight) * (oob_err / total_energy).mean()

    return band_loss


def apply_zero_phase_bandpass(
    x: np.ndarray,
    sfreq: float,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass to ``[N, C, T]`` float32 array."""
    arr = np.asarray(x, dtype=np.float64)
    nyq = 0.5 * float(sfreq)
    hi = min(float(high_hz), nyq - 1.0)
    lo = max(float(low_hz), 0.1)
    if lo >= hi:
        return arr.astype(np.float32)
    sos = signal.butter(int(order), [lo, hi], btype="bandpass", fs=float(sfreq), output="sos")
    orig_shape = arr.shape
    flat = arr.reshape(-1, orig_shape[-1])
    padlen = 3 * (2 * len(sos) + 1)
    if orig_shape[-1] <= padlen:
        return arr.astype(np.float32)
    filtered = signal.sosfiltfilt(sos, flat, axis=-1)
    return filtered.reshape(orig_shape).astype(np.float32)


def overlap_add_multichannel(
    x: np.ndarray,
    window_fn,
    window_size: int = 256,
    hop_size: int = 128,
    norm_mode: str = "trial_rms",
    batch_windows: int = 128,
    eps: float = 1e-8,
) -> np.ndarray:
    """Boundary-safe constant-power cosine-squared overlap-add preserving multi-channel structure.

    Args:
        x: Array of shape ``[N, C, T]``.
        window_fn: Callable mapping ``[B, C, window_size]`` -> ``[B, C, window_size]``.
        window_size: Window length in samples.
        hop_size: Step size between adjacent windows (``0 < hop_size < window_size``).
        norm_mode: ``"trial_rms"`` (single scalar RMS per ``(trial, window)`` across all
            channels, preserving inter-channel amplitude ratios), ``"per_channel"``, or
            ``"none"``.
        batch_windows: Maximum multi-channel windows per forward call.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected [N, C, T] array, got shape {arr.shape}")
    if not 0 < hop_size < window_size:
        raise ValueError(f"hop_size must satisfy 0 < hop_size < window_size, got {hop_size}/{window_size}")

    orig_t = arr.shape[-1]
    if orig_t < window_size:
        padded = np.pad(arr, ((0, 0), (0, 0), (0, window_size - orig_t)), mode="reflect")
    else:
        padded = arr

    n_trials, n_ch, n_points = padded.shape
    starts = _window_starts(n_points, window_size, hop_size)
    n_starts = len(starts)

    # Shape: [n_starts * n_trials, C, window_size]
    windows = np.stack([padded[:, :, s : s + window_size] for s in starts], axis=0)
    rows = windows.reshape(-1, n_ch, window_size)

    if norm_mode == "trial_rms":
        scale = np.sqrt(np.mean(np.square(rows), axis=(1, 2), keepdims=True))
        scale = np.where(scale < eps, np.ones_like(scale), scale).astype(np.float32)
        rows_in = (rows / scale).astype(np.float32)
    elif norm_mode == "per_channel":
        scale = np.std(rows, axis=-1, keepdims=True)
        scale = np.where(scale < eps, np.ones_like(scale), scale).astype(np.float32)
        rows_in = (rows / scale).astype(np.float32)
    elif norm_mode == "none":
        scale = None
        rows_in = rows
    else:
        raise ValueError(f"Unsupported norm_mode='{norm_mode}'")

    out_rows = np.empty_like(rows_in, dtype=np.float32)
    for start_idx in range(0, len(rows_in), batch_windows):
        end_idx = start_idx + batch_windows
        chunk = np.asarray(window_fn(rows_in[start_idx:end_idx]), dtype=np.float32)
        if chunk.shape != rows_in[start_idx:end_idx].shape:
            raise ValueError(
                f"window_fn changed shape: expected {rows_in[start_idx:end_idx].shape}, got {chunk.shape}"
            )
        out_rows[start_idx:end_idx] = chunk

    if scale is not None:
        out_rows = (out_rows * scale).astype(np.float32)

    out_windows = out_rows.reshape(n_starts, n_trials, n_ch, window_size)
    output = np.zeros((n_trials, n_ch, n_points), dtype=np.float32)
    weight_sum = np.zeros((1, 1, n_points), dtype=np.float32)
    for idx, start in enumerate(starts):
        end = start + window_size
        w = _crossfade_weight(start, end, n_points, window_size, hop_size).reshape(1, 1, window_size)
        output[:, :, start:end] += out_windows[idx] * w
        weight_sum[:, :, start:end] += w

    output /= np.maximum(weight_sum, 1e-8)
    return output[:, :, :orig_t].astype(np.float32)


class DenoFlowDenoiser(BaseDenoiser):
    """MTB-EEG plugin wrapper around ``RectifiedFlowDenoiser``.

    Supports blind multi-channel (e.g. 9-ch SSVEP, 22-ch MI) or single-channel (Sleep)
    denoising with optional passband front-end and trial-global RMS overlap-add.
    """

    mode = "blind"
    causal = False
    requires_calibration = False

    def __init__(
        self,
        model: RectifiedFlowDenoiser,
        *,
        name: str = "DenoFlow",
        device: str = "cpu",
        steps: Optional[int] = None,
        window_size: Optional[int] = None,
        hop_size: Optional[int] = None,
        norm_mode: str = "trial_rms",
        passband_hz: Optional[Tuple[float, float]] = None,
        passband_order: int = 4,
        batch_windows: int = 128,
        per_channel_fallback: bool = False,
    ) -> None:
        self.name = str(name)
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.steps = int(steps if steps is not None else model.steps)
        self.window_size = int(window_size if window_size is not None else model.window_size)
        self.hop_size = int(hop_size if hop_size is not None else self.window_size // 2)
        self.norm_mode = str(norm_mode)
        self.passband_hz = tuple(passband_hz) if passband_hz is not None else None
        self.passband_order = int(passband_order)
        self.batch_windows = int(batch_windows)
        self.per_channel_fallback = bool(per_channel_fallback)
        self.spatial = "multi_channel" if model.n_channels > 1 else "single_channel"

    def _run_batch(self, batch_np: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(np.ascontiguousarray(batch_np, dtype=np.float32)).unsqueeze(1).to(self.device)
            out = self.model.sample(tensor, steps=self.steps).squeeze(1)
            return out.detach().cpu().numpy().astype(np.float32)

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
        if self.passband_hz is not None:
            arr = apply_zero_phase_bandpass(
                arr, sfreq=float(sfreq), low_hz=self.passband_hz[0], high_hz=self.passband_hz[1], order=self.passband_order
            )

        n_trials, n_ch, n_time = arr.shape
        if n_ch == self.model.n_channels:
            return overlap_add_multichannel(
                arr,
                window_fn=self._run_batch,
                window_size=self.window_size,
                hop_size=self.hop_size,
                norm_mode=self.norm_mode,
                batch_windows=self.batch_windows,
            )

        if self.model.n_channels == 1 and self.per_channel_fallback:
            flat = arr.reshape(n_trials * n_ch, 1, n_time)
            out = overlap_add_multichannel(
                flat,
                window_fn=self._run_batch,
                window_size=self.window_size,
                hop_size=self.hop_size,
                norm_mode=self.norm_mode,
                batch_windows=self.batch_windows,
            )
            return out.reshape(n_trials, n_ch, n_time).astype(np.float32)

        raise ValueError(
            f"DenoFlowDenoiser '{self.name}' expects {self.model.n_channels} channels, got {n_ch}"
        )

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    def save_checkpoint(self, path: Union[str, Path], extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "mtb-eeg-denoflow-v1",
            "name": self.name,
            "n_channels": self.model.n_channels,
            "window_size": self.model.window_size,
            "steps": self.steps,
            "net_kwargs": self.model.net_kwargs,
            "hop_size": self.hop_size,
            "norm_mode": self.norm_mode,
            "passband_hz": list(self.passband_hz) if self.passband_hz is not None else None,
            "passband_order": self.passband_order,
            "per_channel_fallback": self.per_channel_fallback,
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
        batch_windows: int = 128,
    ) -> "DenoFlowDenoiser":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = RectifiedFlowDenoiser(
            n_channels=int(payload["n_channels"]),
            window_size=int(payload["window_size"]),
            steps=int(payload["steps"]),
            **dict(payload.get("net_kwargs", {})),
        )
        model.load_state_dict(payload["state_dict"])
        pb = payload.get("passband_hz")
        return cls(
            model,
            name=name or str(payload.get("name", "DenoFlow")),
            device=device,
            steps=steps if steps is not None else int(payload["steps"]),
            window_size=int(payload["window_size"]),
            hop_size=int(payload.get("hop_size", int(payload["window_size"]) // 2)),
            norm_mode=str(payload.get("norm_mode", "trial_rms")),
            passband_hz=(float(pb[0]), float(pb[1])) if pb is not None else None,
            passband_order=int(payload.get("passband_order", 4)),
            batch_windows=batch_windows,
            per_channel_fallback=bool(payload.get("per_channel_fallback", False)),
        )
