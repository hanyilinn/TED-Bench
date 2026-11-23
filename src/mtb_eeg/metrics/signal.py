"""Layer 1: Same-domain signal reconstruction, spectral distortion, removal faithfulness, and BAC.

Includes:
- Standard MTB-EEG Layer-1 metrics: RRMSE, CC, SNR_in/out, SNR_improvement, log-PSD band distance.
- TriX-EEG Level-1 Signal Validity (DS: U_t, U_s, U_CC, U_dSNR, BPS) and Level-2 Removal
  Faithfulness (FS: RAS, RAER, ARE, AGE, CNL) following Lam et al., "Beyond Reconstruction:
  A Unified Framework for Trustworthy and Explainable EEG Artifact Removal Evaluation"
  (arXiv:2611.21781, 2026).
- MTB-EEG extensions: complex-spectral band-wise Conditional Neural Leakage (CNL_band) and
  model-agnostic black-box Band Artifact Consistency (BAC, Eq. 31-34 of TriX-EEG).
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.signal import welch

DEFAULT_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 50.0),
}

SSVEP_HARMONIC_BANDS: Dict[str, Tuple[float, float]] = {
    "f0_8_16": (8.0, 16.0),
    "h2_16_32": (16.0, 32.0),
    "h3_32_48": (32.0, 48.0),
    "h4_48_80": (48.0, 80.0),
}

SLEEP_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "spindle": (12.0, 16.0),
    "beta": (16.0, 30.0),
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


def _to_2d_traces(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 1:
        return x[None, :]
    return x.reshape(-1, x.shape[-1])


def _row_corr(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    ac = a - np.mean(a, axis=-1, keepdims=True)
    bc = b - np.mean(b, axis=-1, keepdims=True)
    num = np.sum(ac * bc, axis=-1)
    den = np.sqrt(np.sum(ac * ac, axis=-1) * np.sum(bc * bc, axis=-1)) + eps
    return num / den


def _ridge_2var_decompose(a_hat: np.ndarray, a_ref: np.ndarray, x_ref: np.ndarray, ridge_frac: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized 2-variable Ridge decomposition: a_hat = beta_a * a_ref + beta_x * x_ref + r.

    Matches TriX-EEG Eq. (20)-(22): lambda = 1e-6 * 0.5 * tr(X^T X), X = [a_ref, x_ref].
    All inputs have shape [M, D]; returns (beta_a [M], beta_x [M]).
    """
    g11 = np.sum(a_ref * a_ref, axis=-1)
    g22 = np.sum(x_ref * x_ref, axis=-1)
    g12 = np.sum(a_ref * x_ref, axis=-1)
    lam = ridge_frac * 0.5 * (g11 + g22) + 1e-18

    d11 = g11 + lam
    d22 = g22 + lam
    det = d11 * d22 - g12 * g12
    det_safe = np.where(np.abs(det) < 1e-24, np.ones_like(det), det)

    r1 = np.sum(a_ref * a_hat, axis=-1)
    r2 = np.sum(x_ref * a_hat, axis=-1)
    beta_a = (d22 * r1 - g12 * r2) / det_safe
    beta_x = (-g12 * r1 + d11 * r2) / det_safe
    return beta_a, beta_x


def compute_signal_validity(
    noisy: np.ndarray,
    denoised: np.ndarray,
    clean: np.ndarray,
    sfreq: float = 256.0,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    delta_snr_max: float = 20.0,
    e_bp_max: float = 1.0,
    eps: float = 1e-10,
) -> Dict[str, float]:
    """TriX-EEG Level-1 Signal Validity (SV -> DS; Lam et al., arXiv:2611.21781, Eq. 6-15).

    All component utilities are computed per (trial, channel) trace and macro-averaged.
    """
    y = _to_2d_traces(noisy)
    xh = _to_2d_traces(denoised)
    x = _to_2d_traces(clean)
    band_map = bands or DEFAULT_BANDS

    # Temporal RRMSE_t
    norm_x = np.linalg.norm(x, axis=-1)
    rrmse_t = np.linalg.norm(xh - x, axis=-1) / (norm_x + eps)
    u_t = 1.0 - np.clip(rrmse_t, 0.0, 1.0)

    # Spectral RRMSE_s via one-sided FFT periodogram (Eq. 7)
    fft_x = np.fft.rfft(x, axis=-1)
    fft_xh = np.fft.rfft(xh, axis=-1)
    psd_x = fft_x.real ** 2 + fft_x.imag ** 2
    psd_xh = fft_xh.real ** 2 + fft_xh.imag ** 2
    rrmse_s = np.linalg.norm(psd_xh - psd_x, axis=-1) / (np.linalg.norm(psd_x, axis=-1) + eps)
    u_s = 1.0 - np.clip(rrmse_s, 0.0, 1.0)

    # Pearson CC (Eq. 10)
    cc = _row_corr(xh, x, eps=eps)
    u_cc = np.clip(cc, 0.0, 1.0)

    # Per-trace SNR improvement (Eq. 11-12)
    p_x = np.mean(x * x, axis=-1)
    p_in = np.mean((y - x) ** 2, axis=-1)
    p_out = np.mean((xh - x) ** 2, axis=-1)
    snr_in = 10.0 * np.log10((p_x + 1e-20) / (p_in + 1e-20))
    snr_out = 10.0 * np.log10((p_x + 1e-20) / (p_out + 1e-20))
    dsnr = snr_out - snr_in
    u_dsnr = np.clip(dsnr / float(delta_snr_max), 0.0, 1.0)

    # Band-Power Preservation Score (BPS, Eq. 13-14)
    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / float(sfreq))
    nyq = 0.5 * float(sfreq)
    band_errs = []
    per_band_err: Dict[str, float] = {}
    for bname, (lo, hi) in band_map.items():
        if lo >= nyq:
            continue
        mask = (freqs >= lo) & (freqs < min(hi, nyq))
        if not mask.any():
            continue
        px_b = np.sum(psd_x[:, mask], axis=-1)
        pxh_b = np.sum(psd_xh[:, mask], axis=-1)
        eb = np.abs(pxh_b - px_b) / (px_b + eps)
        band_errs.append(eb)
        per_band_err[f"E_BP_{bname}"] = float(np.mean(eb))

    if band_errs:
        mean_eb = np.mean(np.stack(band_errs, axis=0), axis=0)
        bps = 1.0 - np.clip(mean_eb / float(e_bp_max), 0.0, 1.0)
    else:
        mean_eb = np.zeros(len(x), dtype=np.float64)
        bps = np.ones(len(x), dtype=np.float64)

    ds = (u_t + u_s + u_cc + u_dsnr + bps) / 5.0
    out: Dict[str, float] = {
        "RRMSE_t": float(np.mean(rrmse_t)),
        "RRMSE_s": float(np.mean(rrmse_s)),
        "CC_sv": float(np.mean(cc)),
        "delta_SNR_trace": float(np.mean(dsnr)),
        "E_BP": float(np.mean(mean_eb)),
        "U_t": float(np.mean(u_t)),
        "U_s": float(np.mean(u_s)),
        "U_CC": float(np.mean(u_cc)),
        "U_dSNR": float(np.mean(u_dsnr)),
        "BPS": float(np.mean(bps)),
        "DS": float(np.mean(ds)),
    }
    out.update(per_band_err)
    return out


def compute_removal_faithfulness(
    noisy: np.ndarray,
    denoised: np.ndarray,
    clean: np.ndarray,
    sfreq: float = 256.0,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    e_raer_max: float = 1.0,
    e_are_max: float = 1.0,
    e_age_max: float = 1.0,
    e_cnl_max: float = 1.0,
    ridge_frac: float = 1e-6,
    eps: float = 1e-10,
) -> Dict[str, float]:
    """TriX-EEG Level-2 Removal Faithfulness (RF -> FS; Eq. 16-27) + Band-Wise Complex CNL.

    Evaluates the removed component ``a_hat = noisy - denoised`` against true artifact
    ``a = noisy - clean`` and clean reference ``x = clean``.

    When ``noisy == clean`` (clean-input identity check, TriX-EEG Table XV), artifact-reference
    terms are returned as ``nan`` while ``clean_norm_leakage = ||a_hat||_2 / ||x||_2``,
    ``CNL``, ``U_CNL``, and band-wise ``CNL_<band>`` remain exact and well-defined.
    """
    y = _to_2d_traces(noisy)
    xh = _to_2d_traces(denoised)
    x = _to_2d_traces(clean)
    a = y - x
    a_hat = y - xh

    norm_a = np.linalg.norm(a, axis=-1)
    norm_ah = np.linalg.norm(a_hat, axis=-1)
    norm_x = np.linalg.norm(x, axis=-1)
    clean_input = bool(np.mean(norm_a) < 1e-8 * max(float(np.mean(norm_x)), 1.0))

    clean_norm_leak = norm_ah / (norm_x + eps)

    if clean_input:
        # Pure clean-input regime (a == 0): a_hat = beta_x * x + r
        beta_x = np.sum(a_hat * x, axis=-1) / (np.sum(x * x, axis=-1) + eps)
        cnl = np.abs(beta_x)
        u_cnl = 1.0 - np.clip(cnl / float(e_cnl_max), 0.0, 1.0)
        out: Dict[str, float] = {
            "RAS": float("nan"),
            "RAER": float("nan"),
            "U_RAER": float("nan"),
            "ARE": float("nan"),
            "U_ARE": float("nan"),
            "beta_a": float("nan"),
            "AGE": float("nan"),
            "U_AGE": float("nan"),
            "beta_x": float(np.mean(beta_x)),
            "CNL": float(np.mean(cnl)),
            "U_CNL": float(np.mean(u_cnl)),
            "FS": float("nan"),
            "clean_norm_leakage": float(np.mean(clean_norm_leak)),
        }
    else:
        ras = np.maximum(0.0, _row_corr(a_hat, a, eps=eps))
        raer = norm_ah / (norm_a + eps)
        u_raer = 1.0 - np.clip(np.abs(raer - 1.0) / float(e_raer_max), 0.0, 1.0)
        are = np.linalg.norm(a_hat - a, axis=-1) / (norm_a + eps)
        u_are = 1.0 - np.clip(are / float(e_are_max), 0.0, 1.0)

        beta_a, beta_x = _ridge_2var_decompose(a_hat, a, x, ridge_frac=ridge_frac)
        age = np.abs(beta_a - 1.0)
        u_age = 1.0 - np.clip(age / float(e_age_max), 0.0, 1.0)
        cnl = np.abs(beta_x)
        u_cnl = 1.0 - np.clip(cnl / float(e_cnl_max), 0.0, 1.0)
        fs = (ras + u_raer + u_are + u_age + u_cnl) / 5.0

        out = {
            "RAS": float(np.mean(ras)),
            "RAER": float(np.mean(raer)),
            "U_RAER": float(np.mean(u_raer)),
            "ARE": float(np.mean(are)),
            "U_ARE": float(np.mean(u_are)),
            "beta_a": float(np.mean(beta_a)),
            "AGE": float(np.mean(age)),
            "U_AGE": float(np.mean(u_age)),
            "beta_x": float(np.mean(beta_x)),
            "CNL": float(np.mean(cnl)),
            "U_CNL": float(np.mean(u_cnl)),
            "FS": float(np.mean(fs)),
            "clean_norm_leakage": float(np.mean(clean_norm_leak)),
        }

    # MTB-EEG extension: complex-spectral band-wise Conditional Neural Leakage (CNL_band)
    band_map = bands or DEFAULT_BANDS
    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / float(sfreq))
    nyq = 0.5 * float(sfreq)
    fx = np.fft.rfft(x, axis=-1)
    fa = np.fft.rfft(a, axis=-1)
    fah = np.fft.rfft(a_hat, axis=-1)

    for bname, (lo, hi) in band_map.items():
        if lo >= nyq:
            continue
        mask = (freqs >= lo) & (freqs < min(hi, nyq))
        if not mask.any():
            continue
        # Stack real and imaginary parts -> exact phase-preserving inner products in band b
        xb = np.concatenate([fx[:, mask].real, fx[:, mask].imag], axis=-1)
        ahb = np.concatenate([fah[:, mask].real, fah[:, mask].imag], axis=-1)
        if clean_input:
            bx_b = np.sum(ahb * xb, axis=-1) / (np.sum(xb * xb, axis=-1) + eps)
            out[f"CNL_{bname}"] = float(np.mean(np.abs(bx_b)))
            out[f"AGE_{bname}"] = float("nan")
        else:
            ab = np.concatenate([fa[:, mask].real, fa[:, mask].imag], axis=-1)
            ba_b, bx_b = _ridge_2var_decompose(ahb, ab, xb, ridge_frac=ridge_frac)
            out[f"CNL_{bname}"] = float(np.mean(np.abs(bx_b)))
            out[f"AGE_{bname}"] = float(np.mean(np.abs(ba_b - 1.0)))

    return out


def compute_band_artifact_consistency(
    denoiser_fn: Callable[[np.ndarray], np.ndarray],
    noisy: np.ndarray,
    clean: np.ndarray,
    sfreq: float = 256.0,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    eps: float = 1e-10,
) -> Dict[str, float]:
    """Model-agnostic black-box Band Artifact Consistency (BAC; TriX-EEG Eq. 31-34).

    Suppresses each frequency band ``b`` in the input ``noisy`` via FFT masking, measures the
    relative change in denoiser output ``I_b = ||f(y) - f(y_{-b})||_2 / (||f(y)||_2 + eps)``,
    and computes total-variation similarity ``BAC = 1 - 0.5 * sum_b |p_b - q_b|`` between
    normalized model sensitivity ``p_b`` and ground-truth artifact spectral share ``q_b``.

    Works identically for black-box classical/spatial baselines (ASR, BandpassNotch, WaveletBayes)
    and deep neural/flow denoisers without requiring gradients.
    """
    y_arr = np.asarray(noisy, dtype=np.float32)
    c_arr = np.asarray(clean, dtype=np.float32)
    a_arr = y_arr - c_arr
    band_map = bands or DEFAULT_BANDS

    freqs = np.fft.rfftfreq(y_arr.shape[-1], d=1.0 / float(sfreq))
    nyq = 0.5 * float(sfreq)
    active_bands = [
        (bname, (freqs >= lo) & (freqs < min(hi, nyq)))
        for bname, (lo, hi) in band_map.items()
        if lo < nyq and bool(((freqs >= lo) & (freqs < min(hi, nyq))).any())
    ]
    if not active_bands:
        return {"BAC": float("nan")}

    base_out = _to_2d_traces(denoiser_fn(y_arr))
    y_2d = _to_2d_traces(y_arr)
    base_rem = y_2d - base_out
    base_norm = np.linalg.norm(base_out, axis=-1) + eps
    rem_norm = np.linalg.norm(base_rem, axis=-1) + eps
    has_removal = np.linalg.norm(base_rem, axis=-1) > 1e-8

    y_fft = np.fft.rfft(y_arr.astype(np.float64), axis=-1)
    a_fft = np.fft.rfft(_to_2d_traces(a_arr), axis=-1)
    a_pow = a_fft.real ** 2 + a_fft.imag ** 2

    sens_out_list = []
    sens_rem_list = []
    art_list = []
    names = []
    for bname, mask in active_bands:
        y_mod_fft = y_fft.copy()
        y_mod_fft[..., mask] = 0.0
        y_mod = np.fft.irfft(y_mod_fft, n=y_arr.shape[-1], axis=-1).astype(np.float32)
        mod_out = _to_2d_traces(denoiser_fn(y_mod))
        mod_rem = _to_2d_traces(y_mod) - mod_out

        # Exact TriX-EEG Eq. (31) on reconstructed output f(y)
        ib_out = np.linalg.norm(base_out - mod_out, axis=-1) / base_norm
        # First-principles corrected BAC on removed component a_hat(y) = y - f(y)
        ib_rem = np.where(has_removal, np.linalg.norm(base_rem - mod_rem, axis=-1) / rem_norm, 0.0)

        qb_raw = np.sum(a_pow[:, mask], axis=-1)
        sens_out_list.append(ib_out)
        sens_rem_list.append(ib_rem)
        art_list.append(qb_raw)
        names.append(bname)

    sens_out_mat = np.stack(sens_out_list, axis=-1)  # [M, B]
    sens_rem_mat = np.stack(sens_rem_list, axis=-1)  # [M, B]
    art_mat = np.stack(art_list, axis=-1)            # [M, B]

    p_out = sens_out_mat / (np.sum(sens_out_mat, axis=-1, keepdims=True) + eps)
    rem_sum = np.sum(sens_rem_mat, axis=-1, keepdims=True)
    p_rem = np.where(rem_sum > eps, sens_rem_mat / (rem_sum + eps), 0.0)
    q_mat = art_mat / (np.sum(art_mat, axis=-1, keepdims=True) + eps)

    bac_out = 1.0 - 0.5 * np.sum(np.abs(p_out - q_mat), axis=-1)
    bac_rem = np.where(
        rem_sum[:, 0] > eps,
        1.0 - 0.5 * np.sum(np.abs(p_rem - q_mat), axis=-1),
        0.0,
    )

    res: Dict[str, float] = {
        "BAC": float(np.mean(bac_rem)),          # corrected removed-component BAC (ideal = 1.0)
        "BAC_trix_eq31": float(np.mean(bac_out)),  # verbatim TriX-EEG Eq. (31) output-space BAC
    }
    for j, bname in enumerate(names):
        res[f"BAC_rem_p_{bname}"] = float(np.mean(p_rem[:, j]))
        res[f"BAC_out_p_{bname}"] = float(np.mean(p_out[:, j]))
        res[f"BAC_art_q_{bname}"] = float(np.mean(q_mat[:, j]))
    return res
