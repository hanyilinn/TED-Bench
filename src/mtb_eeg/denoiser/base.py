"""Core plugin interface for evaluating any EEG denoiser in MTB-EEG."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np


def standardize_per_channel(
    x: np.ndarray, eps: float = 1e-10, subtract_mean: bool = False
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Per-(trial, channel) scale normalization matching EEGdenoiseNet/MTB-EEG convention."""
    arr = np.asarray(x, dtype=np.float32)
    mean = np.mean(arr, axis=-1, keepdims=True) if subtract_mean else np.zeros(arr.shape[:-1] + (1,), dtype=np.float32)
    std = np.std(arr, axis=-1, keepdims=True)
    std_safe = np.where(std < eps, np.ones_like(std), std)
    return ((arr - mean) / std_safe).astype(np.float32), (mean, std_safe)


def restore_amplitude(
    x_norm: np.ndarray, stats: Tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """Invert per-channel standardization back to original physical scale."""
    mean, std_safe = stats
    return (np.asarray(x_norm, dtype=np.float32) * std_safe + mean).astype(np.float32)


def _window_starts(n_points: int, window_size: int, hop_size: int) -> list:
    if n_points <= window_size:
        return [0]
    starts = list(range(0, n_points - window_size + 1, hop_size))
    final_start = n_points - window_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def _crossfade_weight(
    start: int, end: int, n_points: int, window_size: int, hop_size: int
) -> np.ndarray:
    weight = np.ones(window_size, dtype=np.float32)
    overlap = window_size - hop_size
    if overlap <= 0:
        return weight
    phase = np.linspace(0.0, np.pi / 2.0, overlap, dtype=np.float32)
    if start > 0:
        weight[:overlap] = np.sin(phase) ** 2
    if end < n_points:
        weight[-overlap:] = np.cos(phase) ** 2
    return weight


def overlap_add_1d(
    x: np.ndarray,
    window_fn: Callable[[np.ndarray], np.ndarray],
    window_size: int = 512,
    hop_size: int = 256,
    standardize: bool = True,
    batch_windows: int = 2048,
) -> np.ndarray:
    """Boundary-safe constant-power cosine-squared overlap-add over 1D windows.

    Args:
        x: Array of shape ``[N, C, T]``.
        window_fn: Callable mapping ``[B, window_size]`` -> ``[B, window_size]``.
        window_size: Window length in samples (default 512).
        hop_size: Step size between adjacent windows (default 256, 50% overlap).
        standardize: Standardize each channel window before ``window_fn`` and restore after.
        batch_windows: Maximum 1D traces per call to ``window_fn``.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected [N, C, T] array, got shape {arr.shape}")
    if not 0 < hop_size < window_size:
        raise ValueError("hop_size must satisfy 0 < hop_size < window_size")

    orig_t = arr.shape[-1]
    if orig_t < window_size:
        padded = np.pad(arr, ((0, 0), (0, 0), (0, window_size - orig_t)), mode="reflect")
    else:
        padded = arr
    n_trials, n_ch, n_points = padded.shape
    starts = _window_starts(n_points, window_size, hop_size)
    n_starts = len(starts)

    windows = np.stack([padded[:, :, s : s + window_size] for s in starts], axis=0)
    rows = windows.reshape(-1, n_ch, window_size)
    if standardize:
        rows_in, stats = standardize_per_channel(rows)
    else:
        rows_in, stats = rows, None

    flat = rows_in.reshape(-1, window_size)
    out_flat = np.empty_like(flat, dtype=np.float32)
    for i in range(0, len(flat), batch_windows):
        chunk = np.asarray(window_fn(flat[i : i + batch_windows]), dtype=np.float32)
        if chunk.shape != flat[i : i + batch_windows].shape:
            raise ValueError(
                f"window_fn changed shape: expected {flat[i:i+batch_windows].shape}, got {chunk.shape}"
            )
        out_flat[i : i + batch_windows] = chunk

    out_rows = out_flat.reshape(-1, n_ch, window_size)
    if standardize and stats is not None:
        out_rows = restore_amplitude(out_rows, stats)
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


class BaseDenoiser(ABC):
    """Standard plugin base class for all EEG denoisers evaluated on MTB-EEG.

    Subclass this and implement ``denoise()`` to evaluate your method on all
    MTB-EEG tasks and compare directly against the official leaderboard.
    """

    name: str = "UnnamedDenoiser"
    mode: str = "blind"  # "blind" | "oracle_artifact"
    spatial: str = "single_channel"  # "single_channel" | "multi_channel"
    causal: bool = False
    requires_calibration: bool = False

    def fit_calibration(
        self,
        clean_calibration: np.ndarray,
        sfreq: float,
        channel_names: Optional[Sequence[str]] = None,
    ) -> None:
        """Optional train-only clean calibration hook (e.g., for ASR)."""
        del clean_calibration, sfreq, channel_names

    @abstractmethod
    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        """Denoise a batch of EEG segments of shape ``[N, C, T]``."""

    def __call__(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 3 or min(arr.shape) == 0:
            raise ValueError(f"Expected nonempty [N, C, T] array, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Input to denoiser '{self.name}' contains non-finite values")
        out = self.denoise(
            arr,
            sfreq=float(sfreq),
            artifact_type=artifact_type,
            channel_names=channel_names,
            task=task,
        )
        return self.validate_output(arr, out)

    def validate_output(self, x_in: np.ndarray, x_out: np.ndarray) -> np.ndarray:
        out = np.asarray(x_out, dtype=np.float32)
        if out.shape != x_in.shape:
            raise ValueError(f"Denoiser '{self.name}' output shape {out.shape} != input shape {x_in.shape}")
        if not np.isfinite(out).all():
            raise ValueError(f"Denoiser '{self.name}' produced NaN/Inf values")
        return out

    def count_parameters(self) -> Optional[int]:
        """Return trainable/total parameter count, or None for non-parametric methods."""
        return None

    def metadata(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "mode": self.mode,
            "spatial": self.spatial,
            "causal": bool(self.causal),
            "requires_calibration": bool(self.requires_calibration),
            "num_parameters": self.count_parameters(),
        }


class FunctionDenoiser(BaseDenoiser):
    """Wrap any plain Python callable as a ``BaseDenoiser``."""

    def __init__(
        self,
        name: str,
        fn: Callable[..., np.ndarray],
        mode: str = "blind",
        spatial: str = "single_channel",
        causal: bool = False,
        num_parameters: Optional[int] = None,
    ) -> None:
        self.name = name
        self._fn = fn
        self.mode = mode
        self.spatial = spatial
        self.causal = causal
        self._num_parameters = num_parameters

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        return self._fn(x, sfreq=sfreq, artifact_type=artifact_type, channel_names=channel_names, task=task)

    def count_parameters(self) -> Optional[int]:
        return self._num_parameters


class ResidualBlendDenoiser(BaseDenoiser):
    """Residual blending wrapper: ``x_out = (1 - alpha) * x + alpha * inner(x)``."""

    def __init__(self, inner: BaseDenoiser, alpha: float, name: Optional[str] = None) -> None:
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.inner = inner
        self.alpha = float(alpha)
        self.name = name or f"{inner.name}_res{self.alpha:g}"
        self.mode = inner.mode
        self.spatial = inner.spatial
        self.causal = inner.causal
        self.requires_calibration = inner.requires_calibration

    def fit_calibration(
        self,
        clean_calibration: np.ndarray,
        sfreq: float,
        channel_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.inner.fit_calibration(clean_calibration, sfreq, channel_names)

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        if self.alpha == 0.0:
            return np.asarray(x, dtype=np.float32).copy()
        cleaned = self.inner(x, sfreq=sfreq, artifact_type=artifact_type, channel_names=channel_names, task=task)
        if self.alpha == 1.0:
            return cleaned
        return ((1.0 - self.alpha) * np.asarray(x, dtype=np.float32) + self.alpha * cleaned).astype(np.float32)

    def count_parameters(self) -> Optional[int]:
        return self.inner.count_parameters()
