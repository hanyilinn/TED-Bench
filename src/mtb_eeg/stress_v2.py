"""Layer-4 Realism Stress Suite v2 for MTB-EEG:
Non-stationary transient artifact bursts, wearable bad-channel / electrode-pop faults,
and continuous mixed-clean clinical/BCI stream expected-utility evaluation.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def make_burst_mixture(
    x_clean: np.ndarray,
    noise_ref: np.ndarray,
    sfreq: float,
    *,
    burst_snr_db: float = -5.0,
    duty_cycle: float = 0.25,
    taper_fraction: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject localized, smooth-tapered transient artifact bursts into clean EEG trials.

    Unlike stationary 100%-duration mixtures, only ``duty_cycle`` (default 25%) of each
    trial is contaminated at ``burst_snr_db`` local SNR while the remaining 75% stays
    completely artifact-free—testing whether a denoiser cleans bursts without harming
    adjacent clean neural segments.

    Args:
        x_clean: Clean EEG array ``[N, C, T]``.
        noise_ref: Reference artifact array ``[N, C, T]`` (disjoint test partition).
        sfreq: Sampling frequency in Hz (used to enforce minimum physical burst width).
        burst_snr_db: Target local SNR (dB) inside the active burst interval.
        duty_cycle: Fraction of trial duration occupied by the transient burst ``(0, 1)``.
        taper_fraction: Raised-cosine edge taper fraction within the burst window.
        seed: Deterministic RNG seed.

    Returns:
        ``(x_burst_noisy, envelope_mask)`` with shapes ``[N, C, T]`` and ``[N, 1, T]``.
    """
    clean = np.asarray(x_clean, dtype=np.float32)
    noise = np.asarray(noise_ref, dtype=np.float32)
    if clean.shape != noise.shape or clean.ndim != 3:
        raise ValueError(f"Expected matching [N, C, T] arrays, got {clean.shape} vs {noise.shape}")

    n_trials, _, n_time = clean.shape
    min_len = max(8, int(round(0.20 * float(sfreq))))
    burst_len = int(np.clip(round(float(duty_cycle) * n_time), min_len, n_time))

    # Smooth Tukey-like raised-cosine window to avoid unphysical step-edge clicks
    win = np.ones(burst_len, dtype=np.float32)
    edge = int(round(float(taper_fraction) * burst_len))
    if edge >= 2 and 2 * edge < burst_len:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, edge, dtype=np.float32)))
        win[:edge] = ramp
        win[-edge:] = ramp[::-1]

    rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
    out = clean.copy()
    masks = np.zeros((n_trials, 1, n_time), dtype=np.float32)
    target_ratio = float(10.0 ** (-0.05 * float(burst_snr_db)))

    for i in range(n_trials):
        max_start = max(0, n_time - burst_len)
        s = int(rng.randint(0, max_start + 1)) if max_start > 0 else 0
        e = s + burst_len
        c_seg = clean[i, :, s:e]
        n_seg = noise[i, :, s:e] * win[None, :]
        rms_c = float(np.sqrt(np.mean(c_seg * c_seg) + 1e-12))
        rms_n = float(np.sqrt(np.mean(n_seg * n_seg) + 1e-12))
        scale = (rms_c / rms_n) * target_ratio if rms_n > 1e-10 else 0.0
        out[i, :, s:e] = c_seg + (scale * n_seg).astype(np.float32)
        masks[i, 0, s:e] = win

    return out.astype(np.float32), masks


def make_bad_channel_mixture(
    x_base: np.ndarray,
    sfreq: float,
    *,
    n_bad: int = 1,
    fault_type: str = "pop",
    pop_scale: float = 8.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate wearable/clinical electrode hardware faults (impedance pop or flat dropout).

    Args:
        x_base: Base clean or contaminated multi-channel EEG ``[N, C, T]`` (requires ``C >= 2``).
        sfreq: Sampling frequency in Hz.
        n_bad: Number of faulty channels per trial.
        fault_type: ``'pop'`` (high-amplitude impedance pop + mains hum) or ``'dropout'``.
        pop_scale: Fault RMS multiplier relative to healthy trial RMS for ``'pop'``.
        seed: Deterministic RNG seed.

    Returns:
        ``(x_faulty, bad_mask)`` with shapes ``[N, C, T]`` and boolean ``[N, C]``.
    """
    arr = np.asarray(x_base, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] < 2:
        raise ValueError(f"make_bad_channel_mixture requires [N, C>=2, T], got {arr.shape}")

    n_trials, n_ch, n_time = arr.shape
    k_bad = int(np.clip(n_bad, 1, max(1, n_ch // 3)))
    rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
    out = arr.copy()
    bad_mask = np.zeros((n_trials, n_ch), dtype=bool)
    t_sec = np.arange(n_time, dtype=np.float32) / max(float(sfreq), 1.0)

    for i in range(n_trials):
        chosen = rng.choice(n_ch, size=k_bad, replace=False)
        bad_mask[i, chosen] = True
        trial_rms = float(np.sqrt(np.median(np.mean(arr[i] * arr[i], axis=-1)) + 1e-12))
        if trial_rms < 1e-8:
            trial_rms = 1.0
        for c in chosen:
            if fault_type == "dropout":
                out[i, c] = (1e-4 * trial_rms * rng.randn(n_time)).astype(np.float32)
            elif fault_type == "pop":
                # Realistic electrode impedance pop: sudden DC-decaying step + 50 Hz mains pickup + crackle
                t0 = float(rng.uniform(0.10, 0.55) * t_sec[-1])
                tau = float(rng.uniform(0.15, 0.45))
                polarity = 1.0 if rng.rand() >= 0.5 else -1.0
                dt = np.maximum(t_sec - t0, 0.0)
                pop_wave = np.where(t_sec >= t0, polarity * np.exp(-dt / max(tau, 1e-3)), 0.0)
                hum_freq = 50.0 if sfreq > 110.0 else min(25.0, 0.35 * float(sfreq))
                hum_wave = 0.65 * np.sin(2.0 * np.pi * hum_freq * t_sec + float(rng.uniform(0, 2 * np.pi)))
                crackle = 0.35 * rng.randn(n_time).astype(np.float32)
                raw_fault = (pop_wave + hum_wave + crackle).astype(np.float32)
                f_rms = float(np.sqrt(np.mean(raw_fault * raw_fault) + 1e-12))
                out[i, c] = arr[i, c] + (float(pop_scale) * trial_rms / f_rms) * raw_fault
            else:
                raise ValueError(f"Unsupported fault_type: {fault_type}")

    return out.astype(np.float32), bad_mask


def compute_stream_mix_utility(
    clean_score: float,
    clean_pres_score: float,
    mild_noisy_score: float,
    mild_den_score: float,
    severe_noisy_score: float,
    severe_den_score: float,
    *,
    weights: Tuple[float, float, float] = (0.50, 0.25, 0.25),
) -> Dict[str, float]:
    """Compute expected downstream decoding utility on a realistic mixed-clean EEG stream.

    Models continuous clinical/BCI operation where ``w_clean`` (default 50%) of epochs are
    artifact-free, ``w_mild`` (25%) have mild contamination (+5 dB), and ``w_severe`` (25%)
    have severe contamination (-5 dB composite EOG+EMG).
    """
    w0, w1, w2 = (float(weights[0]), float(weights[1]), float(weights[2]))
    w_sum = w0 + w1 + w2
    w0, w1, w2 = w0 / w_sum, w1 / w_sum, w2 / w_sum

    s_noisy = w0 * float(clean_score) + w1 * float(mild_noisy_score) + w2 * float(severe_noisy_score)
    s_den = w0 * float(clean_pres_score) + w1 * float(mild_den_score) + w2 * float(severe_den_score)
    delta_clean = (float(clean_pres_score) - float(clean_score)) * 100.0
    delta_mild = (float(mild_den_score) - float(mild_noisy_score)) * 100.0
    delta_severe = (float(severe_den_score) - float(severe_noisy_score)) * 100.0
    delta_stream = (s_den - s_noisy) * 100.0

    return {
        "stream_noisy_pct": s_noisy * 100.0,
        "stream_denoised_pct": s_den * 100.0,
        "stream_gain_pp": delta_stream,
        "clean_delta_pp": delta_clean,
        "mild_gain_pp": delta_mild,
        "severe_gain_pp": delta_severe,
    }
