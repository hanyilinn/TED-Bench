"""
Unified EEG Resampling Module.

All datasets are resampled to TARGET_SFREQ = 256 Hz.
Denoiser input: 2 seconds × 256 Hz = 512 samples (exact match to model input).

Usage:
    from utils.resample import resample_to_256
    data_256 = resample_to_256(data, orig_sfreq)  # [n_trials, n_ch, n_t] or [n_ch, n_t]
"""
import numpy as np
from scipy.signal import resample_poly
from typing import Union, Tuple

TARGET_SFREQ = 256  # Hz
DENOISER_WINDOW = 512  # samples = 2 seconds @ 256 Hz
WINDOW_DURATION = 2.0  # seconds


def resample_to_256(
    data: np.ndarray,
    orig_sfreq: float,
    axis: int = -1
) -> np.ndarray:
    """
    Resample EEG data to 256 Hz using polyphase filtering.

    Args:
        data: EEG data, any shape, time on `axis`
        orig_sfreq: original sampling rate in Hz
        axis: time axis

    Returns:
        data resampled to 256 Hz (same shape except time axis)
    """
    if orig_sfreq == TARGET_SFREQ:
        return data.astype(np.float32)

    # Polyphase resampling: up=factor_up, down=factor_down
    factor_up = TARGET_SFREQ
    factor_down = orig_sfreq

    # Use scipy's efficient polyphase resampler
    # resample_poly works along last axis
    if axis != -1 and data.ndim > 1:
        data = np.moveaxis(data, axis, -1)

    # Handle multi-dimensional data by flattening non-time dims
    orig_shape = data.shape
    if data.ndim > 1:
        data_flat = data.reshape(-1, data.shape[-1])
    else:
        data_flat = data[np.newaxis, :]

    n_segments = data_flat.shape[0]
    from math import ceil
    n_out = int(ceil(data_flat.shape[1] * TARGET_SFREQ / orig_sfreq))

    out = np.zeros((n_segments, n_out), dtype=np.float32)
    for i in range(n_segments):
        out[i] = resample_poly(data_flat[i].astype(np.float64),
                               TARGET_SFREQ, orig_sfreq).astype(np.float32)

    # Restore original shape
    new_shape = list(orig_shape)
    new_shape[-1] = n_out
    out = out.reshape(new_shape)

    if axis != -1 and data.ndim > 1:
        out = np.moveaxis(out, -1, axis)

    return out


def segment_into_windows(
    data: np.ndarray,
    window_samples: int = DENOISER_WINDOW,
    stride: int = None
) -> np.ndarray:
    """
    Segment long EEG recordings into fixed-length windows.

    Args:
        data: [n_trials, n_channels, n_timepoints] or [n_channels, n_timepoints]
        window_samples: window length in samples (default 512 = 2s @ 256Hz)
        stride: stride between windows (default: window_samples // 2 = 50% overlap)

    Returns:
        windows: [n_windows, n_channels, window_samples]
    """
    if stride is None:
        stride = window_samples // 2  # 50% overlap

    if data.ndim == 2:
        data = data[np.newaxis, :, :]  # [1, n_ch, n_t]

    n_trials, n_channels, n_timepoints = data.shape

    windows = []
    for t in range(n_trials):
        start = 0
        while start + window_samples <= n_timepoints:
            windows.append(data[t, :, start:start + window_samples])
            start += stride

    return np.array(windows, dtype=np.float32)


def prepare_for_denoiser(
    data: np.ndarray,
    orig_sfreq: float,
    segment: bool = True,
    window_samples: int = DENOISER_WINDOW,
    stride: int = None
) -> Tuple[np.ndarray, dict]:
    """
    Full preprocessing pipeline: resample → segment → ready for denoiser.

    Args:
        data: [n_trials, n_channels, n_timepoints]
        orig_sfreq: original sampling rate
        segment: whether to segment into windows
        window_samples: window length (default 512)
        stride: stride for windowing

    Returns:
        (processed_data, metadata)
    """
    meta = {
        "orig_sfreq": orig_sfreq,
        "target_sfreq": TARGET_SFREQ,
        "window_samples": window_samples,
        "window_duration_s": window_samples / TARGET_SFREQ,
        "orig_shape": data.shape,
    }

    # Step 1: Resample
    data_256 = resample_to_256(data, orig_sfreq)
    meta["resampled_shape"] = data_256.shape

    # Step 2: Segment (if needed)
    if segment and data_256.shape[-1] > window_samples:
        data_seg = segment_into_windows(data_256, window_samples, stride)
        meta["n_windows"] = data_seg.shape[0]
        meta["segmented"] = True
        return data_seg, meta
    else:
        # Pad or truncate to exactly window_samples
        if data_256.shape[-1] < window_samples:
            pad_w = window_samples - data_256.shape[-1]
            data_256 = np.pad(data_256, ((0, 0), (0, 0), (0, pad_w)), mode="edge")
        elif data_256.shape[-1] > window_samples:
            data_256 = data_256[..., :window_samples]
        meta["segmented"] = False
        return data_256.astype(np.float32), meta


if __name__ == "__main__":
    # Test resampling
    np.random.seed(42)
    x = np.random.randn(100, 22, 1000).astype(np.float32)  # 4s @ 250Hz (BCIC2a)
    x_256, meta = prepare_for_denoiser(x, 250)
    print(f"BCIC 2a: {x.shape} → {x_256.shape} (meta={meta})")

    # Test DEAP
    x2 = np.random.randn(40, 32, 7680).astype(np.float32)  # 60s @ 128Hz
    x2_256, meta2 = prepare_for_denoiser(x2, 128, stride=256)  # 25% overlap
    print(f"DEAP: {x2.shape} → {x2_256.shape}")
    print(f"  Expected windows: ~{(7680*256/128 - 512) / 256 + 1:.0f}")
