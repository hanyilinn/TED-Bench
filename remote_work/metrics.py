"""
Three-Layer Evaluation Metrics for Task-Oriented EEG Denoising Benchmark.

Layer 1 — Signal Reconstruction (traditional):
  - RRMSE (Relative Root Mean Square Error)
  - CC (Pearson Correlation Coefficient, per-channel mean)
  - SNR_improvement (ΔSNR: output SNR - input SNR, in dB)
  - PSD_distance (log-spectral distance per frequency band)

Layer 2 — Downstream Task Performance:
  - Accuracy
  - Macro-F1
  - Cohen's Kappa
  - AUC (for binary classification)
  - Per-class F1

Layer 3 — Utility Gap Metrics (novel contribution):
  - TUG: Task Utility Gain = TaskMetric(denoised) - TaskMetric(noisy)
  - CGR: Clean Gap Recovery = [Metric(denoised) - Metric(noisy)] / [Metric(clean) - Metric(noisy)]
    → Measures how much of the "recoverable" task performance the denoiser restores.
"""
import numpy as np
from typing import Dict, Optional, List
from scipy.stats import mode
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score,
)


# ==============================================================================
# Layer 1 — Signal Reconstruction Metrics
# ==============================================================================

def compute_rrmse(denoised: np.ndarray, clean: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Relative Root Mean Square Error.

    RRMSE = sqrt(mean((denoised - clean)^2)) / sqrt(mean(clean^2))

    Args:
        denoised, clean: [n_signals, ...]
        axis: time axis

    Returns:
        rrmse: scalar or [n_signals]
    """
    mse = np.mean((denoised - clean) ** 2, axis=axis)
    rms_clean = np.mean(clean ** 2, axis=axis)
    rrmse = np.sqrt(mse) / (np.sqrt(rms_clean) + 1e-10)
    return np.mean(rrmse)


def compute_cc(denoised: np.ndarray, clean: np.ndarray, axis: int = -1) -> float:
    """
    Pearson Correlation Coefficient (per-channel averaged).

    CC = mean over channels of corr(denoised_ch, clean_ch)
    """
    d = denoised - np.mean(denoised, axis=axis, keepdims=True)
    c = clean - np.mean(clean, axis=axis, keepdims=True)
    cc = np.sum(d * c, axis=axis) / (
        np.sqrt(np.sum(d ** 2, axis=axis))
        * np.sqrt(np.sum(c ** 2, axis=axis))
        + 1e-10
    )
    return float(np.mean(cc))


def compute_snr(signal: np.ndarray, noise: np.ndarray, axis: int = -1) -> float:
    """
    Signal-to-Noise Ratio in dB.

    SNR = 10 * log10( power(signal) / power(noise) )
    """
    # The injector scales using one RMS over all valid elements.  Computing
    # mean channel-wise dB here answers a different question and caused large
    # apparent target-SNR errors.
    del axis  # retained for API compatibility
    p_signal = float(np.mean(np.square(signal, dtype=np.float64)))
    p_noise = float(np.mean(np.square(noise, dtype=np.float64)))
    return float(10 * np.log10((p_signal + 1e-20) / (p_noise + 1e-20)))


def compute_snr_improvement(noisy: np.ndarray, denoised: np.ndarray,
                            clean: np.ndarray) -> float:
    """ΔSNR = SNR(denoised, clean) - SNR(noisy, clean)"""
    noise_denoised = denoised - clean
    noise_noisy = noisy - clean
    snr_out = compute_snr(clean, noise_denoised)
    snr_in = compute_snr(clean, noise_noisy)
    return snr_out - snr_in


def compute_psd_distance(denoised: np.ndarray, clean: np.ndarray,
                         sfreq: float = 256.0,
                         bands: Optional[Dict[str, tuple]] = None) -> Dict[str, float]:
    """
    Log-spectral distance per frequency band.

    PSD_dist = |log10(mean_psd_denoised) - log10(mean_psd_clean)| per band

    Args:
        bands: dict of {band_name: (low_hz, high_hz)}.
               Default: delta(0.5-4), theta(4-8), alpha(8-13),
                        beta(13-30), low_gamma(30-50)

    Returns:
        {band_name: psd_distance}
    """
    if bands is None:
        bands = {
            "delta": (0.5, 4),
            "theta": (4, 8),
            "alpha": (8, 13),
            "beta": (13, 30),
            "low_gamma": (30, 50),
        }

    clean_powers = _compute_all_band_powers(clean, sfreq, bands)
    denoised_powers = _compute_all_band_powers(denoised, sfreq, bands)
    return {
        name: float(np.mean(np.abs(
            np.log10(denoised_powers[name] + 1e-10)
            - np.log10(clean_powers[name] + 1e-10)
        )))
        for name in bands
    }


def _compute_all_band_powers(
    data: np.ndarray,
    sfreq: float,
    bands: Dict[str, tuple],
    batch_size: int = 128,
) -> Dict[str, np.ndarray]:
    """Compute Welch once per batch, then integrate every requested band.

    This is mathematically identical to the former trial/channel loops but
    avoids five repeated Welch calls per signal and bounds temporary PSD memory.
    """
    from scipy.signal import welch

    values = np.asarray(data)
    squeeze = values.ndim == 1
    if squeeze:
        values = values[np.newaxis, :]
    output_shape = values.shape[:-1]
    powers = {
        name: np.empty(output_shape, dtype=np.float64) for name in bands
    }
    n_items = values.shape[0]
    for start in range(0, n_items, batch_size):
        stop = min(start + batch_size, n_items)
        frequencies, psd = welch(
            values[start:stop],
            fs=sfreq,
            nperseg=min(512, values.shape[-1]),
            axis=-1,
        )
        for name, (low, high) in bands.items():
            mask = (frequencies >= low) & (frequencies < high)
            powers[name][start:stop] = np.trapz(
                psd[..., mask], frequencies[mask], axis=-1
            )
    if squeeze:
        return {name: value[0] for name, value in powers.items()}
    return powers


def _compute_band_power(data: np.ndarray, sfreq: float,
                        low: float, high: float) -> np.ndarray:
    """Compute band power using Welch PSD for each trial/channel."""
    return _compute_all_band_powers(
        data, sfreq, {"requested": (low, high)}
    )["requested"]


def compute_all_signal_metrics(noisy: np.ndarray, denoised: np.ndarray,
                               clean: np.ndarray, sfreq: float = 256.0) -> Dict[str, float]:
    """Compute all Layer 1 signal metrics in one call."""
    metrics = {}
    metrics["RRMSE"] = float(compute_rrmse(denoised, clean))
    metrics["CC"] = float(compute_cc(denoised, clean))
    metrics["SNR_in"] = float(compute_snr(clean, noisy - clean))
    metrics["SNR_out"] = float(compute_snr(clean, denoised - clean))
    metrics["SNR_improvement"] = float(compute_snr_improvement(noisy, denoised, clean))

    psd_dist = compute_psd_distance(denoised, clean, sfreq)
    for band, val in psd_dist.items():
        metrics[f"PSD_{band}"] = val

    return metrics


# ==============================================================================
# Layer 2 — Task Performance Metrics
# ==============================================================================

def compute_task_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                         y_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Compute downstream task performance metrics.

    Args:
        y_true: ground truth labels
        y_pred: predicted labels
        y_proba: predicted probabilities (for AUC)

    Returns:
        dict with accuracy, macro_f1, kappa, and optionally AUC
    """
    metrics = {}
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["balanced_accuracy"] = float(
        balanced_accuracy_score(y_true, y_pred)
    )
    metrics["macro_f1"] = float(f1_score(y_true, y_pred, average="macro"))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    metrics["kappa"] = kappa if np.isfinite(kappa) else None

    labels = np.unique(y_true)
    n_classes = len(labels)
    if n_classes == 2 and y_proba is not None:
        try:
            positive_scores = y_proba[:, 1]
            metrics["auc"] = float(roc_auc_score(y_true, positive_scores))
            metrics["average_precision"] = float(
                average_precision_score(y_true, positive_scores)
            )
        except ValueError:
            pass
    if n_classes == 2:
        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=labels
        ).ravel()
        metrics["sensitivity"] = float(tp / (tp + fn)) if tp + fn else None
        metrics["specificity"] = float(tn / (tn + fp)) if tn + fp else None

    # Per-class F1
    per_class = f1_score(y_true, y_pred, labels=labels, average=None)
    for label, score in zip(labels, per_class):
        metrics[f"f1_class_{label}"] = float(score)

    return metrics


# ==============================================================================
# Layer 3 — Utility Gap Metrics (novel contribution)
# ==============================================================================

def compute_task_utility_gain(task_metric_denoised: float,
                              task_metric_noisy: float) -> float:
    """
    TUG: Task Utility Gain.

    TUG = TaskMetric(denoised_EEG) - TaskMetric(noisy_EEG)

    Positive TUG → denoising helped the task.
    Negative TUG → denoising harmed the task.
    """
    return task_metric_denoised - task_metric_noisy


def compute_clean_gap_recovery(task_metric_denoised: float,
                               task_metric_noisy: float,
                               task_metric_clean: float) -> Optional[float]:
    """
    CGR: Clean Gap Recovery.

    CGR = [Metric(denoised) - Metric(noisy)] / [Metric(clean) - Metric(noisy)]

    Interpretation:
      - CGR = 1.0 → perfect recovery (denoised = clean performance)
      - CGR = 0.5 → recovered half of the clean-noisy gap
      - CGR = 0.0 → no improvement over noisy
      - CGR < 0.0 → denoising made things worse than noisy

    This metric answers: "What fraction of the theoretically recoverable
    task performance did the denoiser restore?"
    """
    gap = task_metric_clean - task_metric_noisy
    if not np.isfinite(gap) or gap <= 0.01:
        return None  # No stable, positive gap to recover
    return (task_metric_denoised - task_metric_noisy) / gap


def compute_utility_metrics(task_metrics_clean: Dict[str, float],
                            task_metrics_noisy: Dict[str, float],
                            task_metrics_denoised: Dict[str, float]) -> Dict[str, dict]:
    """
    Compute TUG and CGR for each task metric.

    Returns:
        {"TUG": {metric: value, ...}, "CGR": {metric: value, ...}}
    """
    tug = {}
    cgr = {}
    for key in task_metrics_clean:
        if (
            key in task_metrics_noisy
            and key in task_metrics_denoised
            and task_metrics_clean[key] is not None
            and task_metrics_noisy[key] is not None
            and task_metrics_denoised[key] is not None
        ):
            tug[key] = compute_task_utility_gain(
                task_metrics_denoised[key], task_metrics_noisy[key]
            )
            cgr[key] = compute_clean_gap_recovery(
                task_metrics_denoised[key], task_metrics_noisy[key],
                task_metrics_clean[key]
            )
    return {"TUG": tug, "CGR": cgr}


# ==============================================================================
# Subject-wise Analysis
# ==============================================================================

def compute_subject_wise_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                                 subject_ids: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Compute per-subject accuracy and F1.

    Returns:
        {"accuracy": [n_subjects], "f1": [n_subjects]}
    """
    unique_subjects = np.unique(subject_ids)
    accs = np.zeros(len(unique_subjects))
    f1s = np.zeros(len(unique_subjects))

    for i, sid in enumerate(unique_subjects):
        mask = subject_ids == sid
        accs[i] = accuracy_score(y_true[mask], y_pred[mask])
        f1s[i] = f1_score(y_true[mask], y_pred[mask], average="macro")

    return {"accuracy": accs, "f1": f1s}
