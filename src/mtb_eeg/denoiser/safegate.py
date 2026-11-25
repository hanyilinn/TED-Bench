"""SafeGateDenoiser: Model-agnostic, zero-label adaptive residual trust gate and
hardware sensor-fault guard for plug-and-play EEG artifact removal.

Solves three practical deployment failures identified in MTB-EEG Phases 1-5:
1. **Bad-Channel / Electrode-Pop Isolation**: Detects popping/saturated or dropped-out
   electrodes within each single multi-channel trial via robust inter-electrode MAD
   statistics and repairs them via healthy-channel spatial median before spatial denoising,
   preventing multi-channel models (DenoFlow-MC, ASR, SpatialBandFlow) from broadcasting
   single-electrode hardware faults across the entire montage.
2. **Clean-EEG & Mild-SNR Protection**: Dynamically computes a smooth time-varying
   per-segment trust gate ``g(t) in [0, 1]`` from (a) optional unlabelled baseline
   calibration (``fit_calibration(X_cal)``), (b) within-trial burst non-stationarity,
   and (c) intrinsic artifact spectral/kurtosis signatures (ocular delta surge, myogenic
   >25 Hz floor, sharp spikes).
3. **Self-Consistent Neural-Theft Veto**: Caps maximum signal energy removal when an
   off-the-shelf denoiser attempts to erase >40% of core physiological band energy on
   low-kurtosis, non-EMG segments—automatically rescuing zero-shot Sleep N3 slow-wave
   collapse without manual alpha tuning.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from mtb_eeg.denoiser.base import BaseDenoiser


def repair_bad_channels_per_trial(
    x: np.ndarray,
    *,
    pop_mad_thresh: float = 6.0,
    pop_ratio_thresh: float = 3.8,
    dropout_ratio_thresh: float = 0.03,
    max_bad_fraction: float = 0.34,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect and repair hardware-faulty channels within each trial independently.

    Operates strictly within each trial ``x[i]`` (never leaking across trials). Requires
    ``C >= 4`` channels; returns ``(x_copy, empty_mask)`` unchanged for ``C < 4``.
    """
    arr = np.asarray(x, dtype=np.float32)
    n_trials, n_ch, _ = arr.shape
    bad_mask = np.zeros((n_trials, n_ch), dtype=bool)
    if n_ch < 4:
        return arr.copy(), bad_mask

    out = arr.copy()
    max_bad = max(1, int(np.floor(float(max_bad_fraction) * n_ch)))

    for i in range(n_trials):
        ch_rms = np.sqrt(np.mean(arr[i] * arr[i], axis=-1) + 1e-12)
        med = float(np.median(ch_rms))
        if med < 1e-10:
            continue
        mad = float(1.4826 * np.median(np.abs(ch_rms - med)) + 1e-12)
        hi_cut = max(med * float(pop_ratio_thresh), med + float(pop_mad_thresh) * max(mad, 0.15 * med))
        lo_cut = med * float(dropout_ratio_thresh)

        is_pop = ch_rms > hi_cut
        is_drop = ch_rms < lo_cut
        cand = np.where(is_pop | is_drop)[0]
        if cand.size == 0 or cand.size > max_bad:
            continue

        healthy = np.where(~(is_pop | is_drop))[0]
        if healthy.size < 2:
            continue

        bad_mask[i, cand] = True
        # Robust spatial median across healthy channels preserves shared cortical rhythm
        # without injecting cross-channel artifact spikes.
        ref_wave = np.median(arr[i, healthy], axis=0).astype(np.float32)
        out[i, cand] = ref_wave[None, :]

    return out, bad_mask


class SafeGateDenoiser(BaseDenoiser):
    """Universal adaptive trust-gating and bad-channel-guarding wrapper around any BaseDenoiser."""

    def __init__(
        self,
        base_denoiser: BaseDenoiser,
        *,
        name: Optional[str] = None,
        repair_bad_channels: bool = True,
        neural_theft_guard: bool = True,
        subwin_sec: float = 0.5,
        min_gate_calibrated: float = 0.02,
        min_gate_uncalibrated: float = 0.12,
        max_safe_removal_ratio: float = 0.30,
        gate_band_hz: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.base = base_denoiser
        self.name = name or f"{base_denoiser.name}+SafeGate"
        self.mode = base_denoiser.mode
        self.spatial = base_denoiser.spatial
        self.causal = base_denoiser.causal
        self.repair_bad_channels = bool(repair_bad_channels)
        self.neural_theft_guard = bool(neural_theft_guard)
        self.subwin_sec = float(subwin_sec)
        self.min_gate_calibrated = float(min_gate_calibrated)
        self.min_gate_uncalibrated = float(min_gate_uncalibrated)
        self.max_safe_removal_ratio = float(max_safe_removal_ratio)
        self.gate_band_hz = gate_band_hz

        # Optional unlabelled baseline calibration statistics
        self._cal_rms_q85: Optional[float] = None
        self._cal_hf_ratio_q85: Optional[float] = None

    def fit_calibration(
        self,
        x_clean_cal: np.ndarray,
        sfreq: float,
        channel_names: Optional[Sequence[str]] = None,
    ) -> "SafeGateDenoiser":
        """Record unlabelled baseline amplitude & spectral floor (zero class labels used)."""
        if hasattr(self.base, "fit_calibration"):
            try:
                self.base.fit_calibration(x_clean_cal, sfreq=sfreq, channel_names=channel_names)  # type: ignore[attr-defined]
            except Exception:
                pass

        arr = np.asarray(x_clean_cal, dtype=np.float32)
        if arr.ndim == 3 and arr.size > 0:
            if self.repair_bad_channels and arr.shape[1] >= 4:
                arr, _ = repair_bad_channels_per_trial(arr)
            arr_eval = self._band_view(arr, float(sfreq))
            win = max(16, min(arr_eval.shape[-1], int(round(self.subwin_sec * float(sfreq)))))
            n_sub = max(1, arr_eval.shape[-1] // win)
            trimmed = arr_eval[..., : n_sub * win].reshape(arr_eval.shape[0], arr_eval.shape[1], n_sub, win)
            sub_rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 3)) + 1e-12)  # [N, n_sub]
            self._cal_rms_q85 = float(np.percentile(sub_rms, 85.0))

            # High-frequency (>25 Hz) power fraction on baseline EEG
            spec = np.abs(np.fft.rfft(arr, axis=-1)) ** 2
            freqs = np.fft.rfftfreq(arr.shape[-1], d=1.0 / max(float(sfreq), 1.0))
            hf_mask = freqs >= min(25.0, 0.38 * float(sfreq))
            core_mask = (freqs >= 1.0) & (freqs < min(25.0, 0.38 * float(sfreq)))
            if np.any(hf_mask) and np.any(core_mask):
                hf_e = np.mean(spec[..., hf_mask], axis=(1, 2))
                co_e = np.mean(spec[..., core_mask], axis=(1, 2)) + 1e-12
                self._cal_hf_ratio_q85 = float(np.percentile(hf_e / co_e, 85.0))
        return self

    def _band_view(self, arr: np.ndarray, sfreq: float) -> np.ndarray:
        if self.gate_band_hz is None:
            return arr
        lo, hi = float(self.gate_band_hz[0]), min(float(self.gate_band_hz[1]), 0.49 * sfreq)
        if lo >= hi:
            return arr
        spec = np.fft.rfft(arr, axis=-1)
        freqs = np.fft.rfftfreq(arr.shape[-1], d=1.0 / max(sfreq, 1.0))
        mask = ((freqs >= lo) & (freqs <= hi)).astype(np.float32)
        return np.fft.irfft(spec * mask[None, None, :], n=arr.shape[-1], axis=-1).astype(np.float32)

    def _compute_subwindow_gates(
        self,
        y: np.ndarray,
        y_den: np.ndarray,
        sfreq: float,
    ) -> np.ndarray:
        """Compute smooth time-varying gate ``g`` of shape ``[N, 1, T]`` strictly per-trial."""
        n_trials, n_ch, n_time = y.shape
        y_eval = self._band_view(y, sfreq)
        rem_all = self._band_view(y - y_den, sfreq)
        win = max(16, min(n_time, int(round(self.subwin_sec * float(sfreq)))))
        hop = max(8, win // 2)
        starts = list(range(0, max(1, n_time - win + 1), hop))
        if starts[-1] + win < n_time:
            starts.append(max(0, n_time - win))

        freqs = np.fft.rfftfreq(win, d=1.0 / max(float(sfreq), 1.0))
        hf_mask = freqs >= min(24.0, 0.38 * float(sfreq))
        delta_mask = (freqs >= 0.4) & (freqs <= 3.5)
        mid_mask = (freqs > 4.0) & (freqs <= min(22.0, 0.35 * float(sfreq)))

        gates_num = np.zeros((n_trials, n_time), dtype=np.float32)
        gates_den = np.zeros((n_trials, n_time), dtype=np.float32)
        taper = np.hanning(win).astype(np.float32)
        if win < 8 or float(taper.max()) <= 0.0:
            taper = np.ones(win, dtype=np.float32)
        else:
            taper = np.maximum(taper, 0.15)

        # Precompute per-trial quiet baseline (20th percentile sub-window RMS within each trial)
        sub_rms_list = []
        for s in starts:
            seg = y_eval[:, :, s : s + win]
            sub_rms_list.append(np.sqrt(np.mean(seg * seg, axis=(1, 2)) + 1e-12))
        sub_rms_mat = np.stack(sub_rms_list, axis=1)  # [N, n_win]
        trial_quiet_rms = np.percentile(sub_rms_mat, 20.0, axis=1) + 1e-12  # [N]

        for w_idx, s in enumerate(starts):
            e = s + win
            seg_y = y[:, :, s:e]
            seg_rem = rem_all[:, :, s:e]
            seg_rms = sub_rms_mat[:, w_idx]  # [N]

            # 1. Within-trial transient burst evidence (catches localized blinks/EMG bursts)
            burst_ratio = seg_rms / trial_quiet_rms
            ev_burst = np.clip((burst_ratio - 1.32) / 0.65, 0.0, 1.0)

            # 2. Spectral & kurtosis artifact evidence (strictly single-window)
            med = np.median(seg_y, axis=-1, keepdims=True)
            mad = 1.4826 * np.median(np.abs(seg_y - med), axis=-1) + 1e-8  # [N, C]
            crest = np.max(np.abs(seg_y - med) / mad[..., None], axis=(1, 2))  # [N]
            ev_spike = np.clip((crest - 4.2) / 2.2, 0.0, 1.0)

            spec_y = np.abs(np.fft.rfft(seg_y, axis=-1)) ** 2
            mid_e = np.mean(spec_y[..., mid_mask], axis=(1, 2)) + 1e-12 if np.any(mid_mask) else np.ones(n_trials)
            if np.any(hf_mask):
                hf_e = np.mean(spec_y[..., hf_mask], axis=(1, 2))
                hf_ref = self._cal_hf_ratio_q85 if self._cal_hf_ratio_q85 is not None else 0.35
                ev_emg = np.clip(((hf_e / mid_e) / max(hf_ref, 0.08) - 1.08) / 0.85, 0.0, 1.0)
            else:
                ev_emg = np.zeros(n_trials, dtype=np.float32)

            # Spatial dipole delta asymmetry (only for C >= 4 so 1-ch Sleep N3 slow-waves are NEVER misclassified as EOG!)
            if n_ch >= 4 and np.any(delta_mask):
                ch_del = np.mean(spec_y[..., delta_mask], axis=-1)  # [N, C]
                del_cv = np.std(ch_del, axis=1) / (np.mean(ch_del, axis=1) + 1e-12)
                del_ratio = np.mean(ch_del, axis=1) / mid_e
                ev_eog = np.clip((del_cv - 0.85) / 0.75, 0.0, 1.0) * np.clip((del_ratio - 4.0) / 8.0, 0.0, 1.0)
            else:
                ev_eog = np.zeros(n_trials, dtype=np.float32)

            # 3. Optional unlabelled baseline RMS excess evidence
            if self._cal_rms_q85 is not None and self._cal_rms_q85 > 1e-10:
                cal_ratio = seg_rms / self._cal_rms_q85
                ev_cal = np.clip((cal_ratio - 1.02) / 0.45, 0.0, 1.0)
                art_ev = np.maximum.reduce([ev_cal, ev_burst, 0.85 * ev_emg, 0.75 * ev_spike])
                g_raw = self.min_gate_calibrated + (1.0 - self.min_gate_calibrated) * art_ev
            else:
                art_ev = np.maximum.reduce([ev_burst, ev_emg, ev_spike, ev_eog])
                # Without X_cal, allow moderate default denoising (0.65 -> 1.0) unless neural-theft veto triggers
                g_raw = np.maximum(self.min_gate_uncalibrated, 0.62 + 0.38 * art_ev)

            # 4. Self-Consistent Neural-Theft Veto:
            # If base_denoiser strips a huge fraction of signal norm when artifact evidence is weak,
            # smoothly cap the blend weight so slow-waves / clean harmonics cannot be annihilated.
            if self.neural_theft_guard:
                rem_rms = np.sqrt(np.mean(seg_rem * seg_rem, axis=(1, 2)) + 1e-12)
                rem_frac = rem_rms / np.maximum(seg_rms, 1e-10)
                allowed_frac = self.max_safe_removal_ratio + (1.0 - self.max_safe_removal_ratio) * art_ev
                veto_scale = np.clip(allowed_frac / np.maximum(rem_frac, 1e-6), 0.08, 1.0)
                g_win = np.minimum(g_raw, veto_scale)
            else:
                g_win = g_raw

            gates_num[:, s:e] += g_win[:, None].astype(np.float32) * taper[None, :]
            gates_den[:, s:e] += taper[None, :]

        g_smooth = gates_num / np.maximum(gates_den, 1e-8)
        return np.clip(g_smooth, 0.0, 1.0)[:, None, :].astype(np.float32)

    def gate_precomputed(
        self,
        y_rep: np.ndarray,
        y_den: np.ndarray,
        sfreq: float,
    ) -> np.ndarray:
        """Apply the SafeGate time-varying blend to an already-computed ``y_den = base(y_rep)``.

        Mathematically identical to ``denoise(x, sfreq)`` whenever ``x`` has no
        hardware-faulty channels (``y_rep == x``), cutting paired ``base`` vs.
        ``base+SafeGate`` benchmark runtime in half.
        """
        yr = np.asarray(y_rep, dtype=np.float32)
        yd = np.asarray(y_den, dtype=np.float32)
        g = self._compute_subwindow_gates(yr, yd, sfreq=float(sfreq))
        return ((1.0 - g) * yr + g * yd).astype(np.float32)

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if self.repair_bad_channels and arr.shape[1] >= 4:
            y_rep, _ = repair_bad_channels_per_trial(arr)
        else:
            y_rep = arr

        y_den = np.asarray(
            self.base(
                y_rep,
                sfreq=sfreq,
                artifact_type=artifact_type,
                channel_names=channel_names,
                task=task,
            ),
            dtype=np.float32,
        )
        return self.gate_precomputed(y_rep, y_den, sfreq=float(sfreq))
