"""Four-layer evaluation metrics and publication-grade statistics."""
from __future__ import annotations

from mtb_eeg.metrics.efficiency import profile_denoiser
from mtb_eeg.metrics.signal import (
    compute_all_signal_metrics,
    compute_cc,
    compute_psd_distance,
    compute_rrmse,
    compute_snr,
    compute_snr_improvement,
)
from mtb_eeg.metrics.stats import (
    cluster_bootstrap_ci,
    holm_bonferroni,
    paired_wilcoxon,
    summarize_unit_metric,
)
from mtb_eeg.metrics.utility import compute_effects, recovery_fraction, score_predictions

__all__ = [
    "compute_rrmse",
    "compute_cc",
    "compute_snr",
    "compute_snr_improvement",
    "compute_psd_distance",
    "compute_all_signal_metrics",
    "score_predictions",
    "recovery_fraction",
    "compute_effects",
    "profile_denoiser",
    "cluster_bootstrap_ci",
    "paired_wilcoxon",
    "holm_bonferroni",
    "summarize_unit_metric",
]
