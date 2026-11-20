"""Publication-grade paired statistics: Cluster Bootstrap CI + Wilcoxon + Holm-Bonferroni."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon


def cluster_bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 5000,
    ci: float = 0.95,
    seed: int = 20261102,
) -> Tuple[float, float, float]:
    """Compute mean and percentile bootstrap confidence interval over independent units."""
    arr = np.asarray([float(v) for v in values if v is not None and np.isfinite(float(v))], dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(int(n_resamples), len(arr)))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - float(ci)) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return mean_val, float(lo), float(hi)


def paired_wilcoxon(
    x: Sequence[float],
    y: Optional[Sequence[float]] = None,
    min_units: int = 6,
    n_resamples: int = 5000,
    seed: int = 20261102,
) -> Dict[str, object]:
    """Two-sided paired Wilcoxon signed-rank test + bootstrap CI on ``d = x - y`` (or ``x`` vs 0)."""
    xa = np.asarray(x, dtype=np.float64)
    diff = xa if y is None else (xa - np.asarray(y, dtype=np.float64))
    diff = diff[np.isfinite(diff)]
    n = int(len(diff))
    mean_v, ci_lo, ci_hi = cluster_bootstrap_ci(diff, n_resamples=n_resamples, seed=seed)
    median_v = float(np.median(diff)) if n > 0 else float("nan")
    pos = int(np.sum(diff > 0))
    neg = int(np.sum(diff < 0))
    zero = int(np.sum(diff == 0))

    p_val: Optional[float] = None
    testable = n >= int(min_units)
    if testable:
        if np.all(diff == 0):
            p_val = 1.0
        else:
            try:
                res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
                p_val = float(res.pvalue)
            except ValueError:
                p_val = 1.0

    return {
        "n_units": n,
        "mean": mean_v,
        "sd": float(np.std(diff, ddof=1)) if n > 1 else 0.0,
        "median": median_v,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "p_value": p_val,
        "testable": testable,
        "positive_units": pos,
        "negative_units": neg,
        "zero_units": zero,
        "negative_unit_fraction": float(neg / n) if n > 0 else float("nan"),
    }


def holm_bonferroni(p_values: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Step-down Holm-Bonferroni familywise error rate correction preserving None entries."""
    indexed = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and np.isfinite(float(p))]
    out: List[Optional[float]] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return out
    indexed.sort(key=lambda pair: pair[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[orig_idx] = float(running_max)
    return out


def summarize_unit_metric(
    values: Sequence[float],
    n_resamples: int = 5000,
    seed: int = 20261102,
    test_against_zero: bool = False,
    min_units: int = 6,
) -> Dict[str, object]:
    """Convenience summary returning mean, CI, optional Wilcoxon p-value, and negative fraction."""
    if test_against_zero:
        return paired_wilcoxon(values, y=None, min_units=min_units, n_resamples=n_resamples, seed=seed)
    arr = np.asarray([float(v) for v in values if v is not None and np.isfinite(float(v))], dtype=np.float64)
    mean_v, ci_lo, ci_hi = cluster_bootstrap_ci(arr, n_resamples=n_resamples, seed=seed)
    return {
        "n_units": int(len(arr)),
        "mean": mean_v,
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
    }
