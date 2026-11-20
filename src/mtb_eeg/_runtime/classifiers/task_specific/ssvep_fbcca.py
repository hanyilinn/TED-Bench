"""FBCCA SSVEP decoder (analytic, training-free) for the artifact-eval branch.

Faithful port of the offline analytic engine validated on BETA and the 40-class
Benchmark (see paper_baselines/ssvep provenance and /tmp/ssvep_eval.py):

  - 5 sub-bands: 10th-order butter band-pass with low cuts [7.8, 15.6, 23.4,
    32.2, 39.0] Hz -> 96 Hz upper cut (FBCCA sub-band analysis).
  - 4 sine/cosine harmonics per target frequency.
  - band weight w_k = k^-1.25 + 0.25  (Chen et al., 2015 FBCCA weighting).
  - per-band score r^2 = largest |eigenvalue| of Sxx^-1 @ Sxy @ Syy^-1 @ Sxy^T
    (the canonical-correlation squared route, ridge 1e-4 on both covariances);
    the classification score is the weighted sum over bands and the decision is
    argmax over target frequencies.

The decoder is window- and frequency-aware: ``predict`` receives full trials
[B, 9, T] (identical length to what was cached / denoised) and slices the
analysis window itself at  [start = int((stim_onset+latency)*sfreq), start+L]
with L = round(window_s*sfreq). No supervised fit happens, so ``_model`` stays
``None`` (the artifact-eval runner only moves/cleans ``_model`` when it is not
None) and no checkpoint is ever written for this classifier.

Usage mirrors the other task_specific classifiers:
    clf = FBCCAClassifier(sfreq=256.0, freqs=split_meta["freqs"], window_s=1.0)
    clf.fit(X_fit, y_fit)            # no-op
    pred = clf.predict(X_test)       # (n_trials,) ints, 0..39
    prob = clf.predict_proba(X_test) # (n_trials, 40) row-softmax of the scores
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy import signal

from classifiers.models import BaseClassifier

# FBCCA analysis parameters (identical to the offline engine).
FB_SUB_BAND_LOW_HZ = (7.8, 15.6, 23.4, 32.2, 39.0)
FB_SUB_BAND_HIGH_HZ = 96.0
FB_SUB_BAND_ORDER = 10
FB_N_HARMONICS = 4
FB_RIDGE = 1e-4
FB_STIM_ONSET_S = 0.5
FB_LATENCY_S = 0.14


def _design_sub_bands(sfreq: float):
    return [
        signal.butter(
            FB_SUB_BAND_ORDER, [lo, FB_SUB_BAND_HIGH_HZ], "bp", fs=sfreq, output="sos"
        )
        for lo in FB_SUB_BAND_LOW_HZ
    ]


def _band_weights() -> np.ndarray:
    """FBCCA sub-band weights w_k = k^-1.25 + 0.25, k=1..n_bands."""
    k = np.arange(1, len(FB_SUB_BAND_LOW_HZ) + 1, dtype=np.float64)
    return np.power(k, -1.25) + 0.25


def _templates(freqs: np.ndarray, n_time: int, sfreq: float) -> np.ndarray:
    """Reference sine/cosine templates [n_freq, 2*n_harmonics, n_time]."""
    t = (np.arange(n_time) + 1) / sfreq  # sample index starting at 1, as offline
    n_freq = len(freqs)
    templates = np.zeros((n_freq, 2 * FB_N_HARMONICS, n_time), dtype=np.float64)
    for f_idx, freq in enumerate(freqs):
        for h in range(1, FB_N_HARMONICS + 1):
            templates[f_idx, 2 * (h - 1), :] = np.sin(2 * np.pi * h * freq * t)
            templates[f_idx, 2 * h - 1, :] = np.cos(2 * np.pi * h * freq * t)
    return templates


def _inv_y_cov(templates: np.ndarray, n_time: int) -> np.ndarray:
    """Ridge-regularised inverse template covariance [n_freq, 2H, 2H]."""
    n_freq = templates.shape[0]
    inv = np.zeros((n_freq, templates.shape[1], templates.shape[1]), dtype=np.float64)
    for f in range(n_freq):
        syy = templates[f] @ templates[f].T / n_time
        inv[f] = np.linalg.inv(syy + FB_RIDGE * np.eye(syy.shape[0]))
    return inv


def _score_band(X: np.ndarray, templates: np.ndarray, syy_inv: np.ndarray) -> np.ndarray:
    """r^2 scores for one filtered band.

    X: [B, 9, L] filtered trials. Returns r2 [B, n_freq] where each entry is the
    largest |eigenvalue| of the 9x9 canonical-correlation matrix product.
    """
    B, _, n_time = X.shape
    sxx = X @ X.transpose(0, 2, 1) / n_time                  # [B,9,9]
    sxx_inv = np.linalg.inv(sxx + FB_RIDGE * np.eye(9)[None])  # [B,9,9]
    n_freq = templates.shape[0]
    r2 = np.zeros((B, n_freq), dtype=np.float64)
    for f in range(n_freq):
        # Sxy = X @ Y_f^T / L  ->  [B,9,2H]
        sxy = np.einsum("bcl,dl->bcd", X, templates[f]) / n_time
        sxy_syy = np.einsum("bcd,de->bce", sxy, syy_inv[f])
        m = np.einsum("bce,bfe->bcf", sxy_syy, sxy)          # [B,9,9]
        c = np.einsum("bde,bef->bdf", sxx_inv, m)            # [B,9,9]
        r2[:, f] = np.abs(np.linalg.eigvals(c)).max(axis=-1)
    return r2


class FBCCAClassifier(BaseClassifier):
    """Training-free 40-class FBCCA decoder (no ``_model`` -> no checkpoint)."""

    def __init__(
        self,
        n_classes: int = 40,
        sfreq: float = 256.0,
        freqs: Optional[Sequence[float]] = None,
        window_s: float = 1.0,
        n_channels: Optional[int] = 9,
        n_timepoints: Optional[int] = None,
        device: str = "cpu",
        **kwargs,
    ):
        super().__init__()
        if freqs is None or len(freqs) != n_classes:
            raise ValueError(
                f"FBCCA needs {n_classes} per-subject target frequencies; got "
                f"{None if freqs is None else len(freqs)}."
            )
        self.n_classes = int(n_classes)
        self.sfreq = float(sfreq)
        self.window_s = float(window_s)
        self.n_channels = int(n_channels) if n_channels else 9
        self.device = device
        self._model = None  # analytic decoder: runner must not touch _model

        self.freqs = np.asarray(freqs, dtype=np.float64)
        # int() truncation (not round) keeps the window aligned with the CNN-Former
        # decode crop: start = int((onset+latency)*sfreq) = 163 @256 Hz.
        self._start_sample = int((FB_STIM_ONSET_S + FB_LATENCY_S) * self.sfreq)
        self._window_len = int(round(self.window_s * self.sfreq))
        self._sub_bands = _design_sub_bands(self.sfreq)
        self._weights = _band_weights()
        # Lazy-built per window length; rebuilt if window length ever changes.
        self._engine_key = (self._window_len, self.sfreq)
        self._templates: Optional[np.ndarray] = None
        self._syy_inv: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # lazy engine build (templates/Syy_inv depend on window length only)
    # ------------------------------------------------------------------
    def _ensure_engine(self) -> None:
        key = (self._window_len, self.sfreq)
        if self._templates is not None and self._engine_key == key:
            return
        n_time = self._window_len
        self._templates = _templates(self.freqs, n_time, self.sfreq)
        self._syy_inv = _inv_y_cov(self._templates, n_time)
        self._engine_key = key

    def _slice_window(self, X: np.ndarray) -> np.ndarray:
        start = self._start_sample
        stop = start + self._window_len
        if stop > X.shape[-1]:
            raise ValueError(
                f"FBCCA window [{start},{stop}) exceeds trial length {X.shape[-1]} "
                f"(window_s={self.window_s})."
            )
        return np.asarray(X, dtype=np.float64)[:, :, start:stop]

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs):
        """No-op: FBCCA is analytic and uses no calibration data."""
        return self

    def _scores(self, X: np.ndarray) -> np.ndarray:
        """Weighted FBCCA score per trial, target [B, n_freq] (larger = better)."""
        self._ensure_engine()
        windowed = self._slice_window(X)
        total = np.zeros((windowed.shape[0], len(self.freqs)), dtype=np.float64)
        for sos, w in zip(self._sub_bands, self._weights):
            band = np.stack(
                [signal.sosfiltfilt(sos, trial, axis=-1) for trial in windowed]
            )
            total += w * _score_band(band, self._templates, self._syy_inv)
        return total

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self._scores(X)
        exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
        return (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self._scores(X), axis=-1).astype(np.int64)
