"""Layer 1: Same-domain signal reconstruction & spectral distortion metrics."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import welch

DEFAULT_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 50.0),
}


def compute_rrmse(denoised: np.ndarray, clean: np.ndarray, axis: int = -1) -> float:
    d = np.asarray(denoised, dtype=np.float64)
    c = np.asarray(clean, dtype=np.float64)
    mse = np.mean((d - c) ** 2, axis=axis)
    rms_clean = np.mean(c ** 2, axis=axis)
    return float(np.mean(np.sqrt(mse) / (np.sqrt(rms_clean) + 1e-10)))


def compute_cc(denoised: np.ndarray, clean: np.ndarray, axis: int = -1) -> float:
    d = np.asarray(denoised, dtype=np.float64)
    c = np.asarray(clean, dtype=np.float64)
    d = d - np.mean(d, axis=axis, keepdims=True)
    c = c - np.mean(c, axis=axis, keepdims=True)
    num = np.sum(d * c, axis=axis)
    den = np.sqrt(np.sum(d ** 2, axis=axis)) * np.sqrt(np.sum(c ** 2, axis=axis)) + 1e-10
    return float(np.mean(num / den))


def compute_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    p_sig = float(np.mean(np.square(signal, dtype=np.float64)))
    p_noi = float(np.mean(np.square(noise, dtype=np.float64)))
    return float(10.0 * np.log10((p_sig + 1e-20) / (p_noi + 1e-20)))


def compute_snr_improvement(noisy: np.ndarray, denoised: np.ndarray, clean: np.ndarray) -> float:
    return compute_snr(clean, denoised - clean) - compute_snr(clean, noisy - clean)


def compute_psd_distance(
    denoised: np.ndarray,
    clean: np.ndarray,
    sfreq: float = 256.0,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, float]:
    band_map = bands or DEFAULT_BANDS
    nperseg = min(int(round(sfreq * 2)), denoised.shape[-1])
    freqs, psd_c = welch(np.asarray(clean, dtype=np.float64), fs=sfreq, nperseg=nperseg, axis=-1)
    _, psd_d = welch(np.asarray(denoised, dtype=np.float64), fs=sfreq, nperseg=nperseg, axis=-1)
    nyq = 0.5 * float(sfreq)
    out: Dict[str, float] = {}
    for bname, (lo, hi) in band_map.items():
        if lo >= nyq:
            out[f"PSD_{bname}"] = float("nan")
            continue
        mask = (freqs >= lo) & (freqs < min(hi, nyq))
        if not mask.any():
            out[f"PSD_{bname}"] = float("nan")
            continue
        pc = float(np.mean(psd_c[..., mask]))
        pd = float(np.mean(psd_d[..., mask]))
        out[f"PSD_{bname}"] = float(abs(np.log10(pd + 1e-20) - np.log10(pc + 1e-20)))
    return out


def compute_all_signal_metrics(
    noisy: np.ndarray,
    denoised: np.ndarray,
    clean: np.ndarray,
    sfreq: float = 256.0,
    measurement_domain: Optional[str] = None,
) -> Dict[str, object]:
    snr_in = compute_snr(clean, noisy - clean)
    snr_out = compute_snr(clean, denoised - clean)
    res: Dict[str, object] = {
        "RRMSE": compute_rrmse(denoised, clean),
        "CC": compute_cc(denoised, clean),
        "SNR_in": snr_in,
        "SNR_out": snr_out,
        "SNR_improvement": snr_out - snr_in,
        "signal_sfreq_hz": float(sfreq),
    }
    if measurement_domain is not None:
        res["measurement_domain"] = measurement_domain
    res.update(compute_psd_distance(denoised, clean, sfreq=sfreq))
    return res
