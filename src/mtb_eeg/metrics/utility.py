"""Layer 2 & Layer 3: Downstream task scores and utility gap estimands."""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score


def score_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str,
    classes: Optional[Sequence[int]] = None,
) -> float:
    yt = np.asarray(y_true).reshape(-1)
    yp = np.asarray(y_pred).reshape(-1)
    if yt.shape != yp.shape or len(yt) == 0:
        raise ValueError(f"Mismatched or empty label arrays: {yt.shape} vs {yp.shape}")

    if metric == "balanced_accuracy":
        if classes is not None:
            recalls = []
            for c in classes:
                tp = int(np.sum((yt == c) & (yp == c)))
                fn = int(np.sum((yt == c) & (yp != c)))
                recalls.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
            return float(np.mean(recalls))
        return float(balanced_accuracy_score(yt, yp))
    if metric in ("macro_f1", "macro_f1_fixed5", "macro_f1_fixed2"):
        if classes is not None:
            labels = list(classes)
        elif metric == "macro_f1_fixed5":
            labels = [0, 1, 2, 3, 4]
        elif metric == "macro_f1_fixed2":
            labels = [0, 1]
        else:
            labels = sorted(set(yt.tolist()) | set(yp.tolist()))
        return float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))
    if metric == "accuracy":
        return float(accuracy_score(yt, yp))
    if metric == "cohen_kappa":
        return float(cohen_kappa_score(yt, yp))
    raise ValueError(f"Unsupported metric: {metric}")


def recovery_fraction(loss: Optional[float], gain: Optional[float], min_loss: float = 0.01) -> Optional[float]:
    if loss is None or gain is None or loss <= min_loss:
        return None
    return float(gain / loss)


def compute_effects(
    clean: Optional[float],
    noisy: Optional[float],
    processed: Optional[float],
    frozen_noisy: Optional[float] = None,
    processed_clean: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """Compute exact MTB-EEG Layer 3 utility estimands (exact parity with benchmark_v1/effects.py)."""
    for value in (clean, noisy, processed, frozen_noisy, processed_clean):
        if value is not None and (not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0):
            raise ValueError(f"Task score must be finite and in [0, 1], got {value}")

    loss = None if (clean is None or noisy is None) else float(clean - noisy)
    gain = None if (noisy is None or processed is None) else float(processed - noisy)
    return {
        "clean_score": None if clean is None else float(clean),
        "noisy_score": None if noisy is None else float(noisy),
        "system_score": None if processed is None else float(processed),
        "corruption_loss": loss,
        "plugin_gain": gain,
        "system_gain_vs_frozen": None if (frozen_noisy is None or processed is None) else float(processed - frozen_noisy),
        "clean_preservation_gain": None if (processed_clean is None or clean is None) else float(processed_clean - clean),
        "remaining_gap": None if (clean is None or processed is None) else float(clean - processed),
        "recovery_fraction": recovery_fraction(loss, gain),
    }
