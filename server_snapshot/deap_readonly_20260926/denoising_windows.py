"""Boundary-safe inference for denoisers trained on 512-point epochs."""
from typing import Callable, Optional

import numpy as np
import torch

from utils.noise_injector_v2 import restore_amplitude, standardize_per_channel


def _window_starts(n_points: int, window_size: int, hop_size: int):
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
    """Return complementary cosine-squared ramps for overlap-add."""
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


def denoise_overlap_add(
    noisy: np.ndarray,
    model_name: str,
    noise_type: str,
    task_name: str,
    use_finetuned: bool,
    device: str,
    window_size: int = 512,
    hop_size: int = 256,
    trial_batch_size: int = 32,
    inference_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    window_batch: int = 0,
) -> np.ndarray:
    """Denoise 512-point windows and reconstruct complete trials by OLA.

    ``inference_fn`` is a test hook accepting and returning standardized NumPy
    arrays. Production calls leave it unset and use the repository denoiser.

    ``window_batch`` (fine-tuned path only, default off) flattens every
    (window position, trial, channel) 512-point series into one tall batch and
    calls the model once per ``window_batch`` rows, instead of once per
    channel per window.  It is numerically the same operator -- see the block
    comment at the call site for why -- and it exists because the per-call
    overhead is enormous relative to the work: denoise_multichannel_ft loops
    over the 62 channels, so one 235-window SEED trial cost 235 x 62 = 14,570
    forward calls and measured 118 s, of which the DE-LDS feature extraction
    that follows was 0.9 s.  0 keeps the original call pattern untouched, and
    the published grid never sets it.
    """
    noisy = np.asarray(noisy, dtype=np.float32)
    if noisy.ndim != 3:
        raise ValueError("noisy must have shape [trial, channel, time]")
    if window_size != 512:
        raise ValueError("benchmark denoisers require exactly 512 input points")
    if not 0 < hop_size < window_size:
        raise ValueError("hop_size must be between 1 and window_size - 1")

    original_points = noisy.shape[-1]
    if original_points < window_size:
        pad = window_size - original_points
        padded = np.pad(noisy, ((0, 0), (0, 0), (0, pad)), mode="reflect")
    else:
        padded = noisy
    n_points = padded.shape[-1]
    starts = _window_starts(n_points, window_size, hop_size)
    output = np.zeros_like(padded, dtype=np.float32)
    weight_sum = np.zeros((1, 1, n_points), dtype=np.float32)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    if inference_fn is None:
        from denoisers.inference import denoise_multichannel

    if window_batch:
        if inference_fn is not None:
            raise ValueError(
                "window_batch cannot be combined with inference_fn: the hook "
                "defines its own batching")
        if not use_finetuned:
            raise ValueError(
                "window_batch is implemented for the fine-tuned path only. "
                "The published grid path (use_finetuned=False) keeps its exact "
                "call pattern so its numbers cannot move.")
        n_trials, n_ch, _ = padded.shape
        # Stack the windows.  standardize_per_channel normalises along the last
        # axis, i.e. per (row, channel), so re-cutting the array into more rows
        # cannot change any statistic -- which is what makes this the same
        # operator as the loop below rather than a similar one.
        windows = np.stack([padded[:, :, s:s + window_size] for s in starts],
                           axis=0)                      # (S, trials, ch, 512)
        rows = windows.reshape(-1, n_ch, window_size)    # (S*trials, ch, 512)
        standardized, scale = standardize_per_channel(rows)
        flat = standardized.reshape(-1, window_size)     # (R, 512) series
        # Each series is independent, so the model can be fed any number of
        # rows per call; only device memory bounds the chunk.
        from denoisers.inference_finetuned import denoise_single_channel_ft
        restored = np.empty_like(flat)
        for i in range(0, flat.shape[0], window_batch):
            chunk = torch.from_numpy(np.ascontiguousarray(
                flat[i:i + window_batch])).float()
            restored[i:i + window_batch] = denoise_single_channel_ft(
                chunk, model_name, noise_type, task_name, dev).numpy()
        denoised = restore_amplitude(restored.reshape(rows.shape), scale)
        denoised = denoised.reshape(len(starts), n_trials, n_ch, window_size)
        for i, start in enumerate(starts):
            end = start + window_size
            weight = _crossfade_weight(
                start, end, n_points, window_size, hop_size
            )[None, None, :]
            output[:, :, start:end] += denoised[i] * weight
            weight_sum[..., start:end] += weight
        if np.any(weight_sum <= 0):
            raise AssertionError("overlap-add left uncovered output samples")
        output /= weight_sum
        return output[..., :original_points].astype(np.float32, copy=False)

    for start in starts:
        end = start + window_size
        weight = _crossfade_weight(
            start, end, n_points, window_size, hop_size
        )[None, None, :]
        for trial_start in range(0, len(padded), trial_batch_size):
            trial_end = min(trial_start + trial_batch_size, len(padded))
            window = padded[trial_start:trial_end, ..., start:end]
            standardized, scale = standardize_per_channel(window)
            if inference_fn is not None:
                restored = restore_amplitude(inference_fn(standardized), scale)
            else:
                tensor = torch.from_numpy(standardized).float()
                if use_finetuned:
                    from denoisers.inference_finetuned import denoise_multichannel_ft
                    prediction = denoise_multichannel_ft(
                        tensor, model_name, noise_type, task_name, dev
                    ).numpy()
                else:
                    prediction = denoise_multichannel(
                        tensor, model_name, noise_type, dev
                    ).numpy()
                restored = restore_amplitude(prediction, scale)
            output[trial_start:trial_end, ..., start:end] += restored * weight
        weight_sum[..., start:end] += weight

    if np.any(weight_sum <= 0):
        raise AssertionError("overlap-add left uncovered output samples")
    output /= weight_sum
    return output[..., :original_points].astype(np.float32, copy=False)


OLA_METADATA = {
    "method": "constant_power_overlap_add",
    "window_points": 512,
    "hop_points": 256,
    "overlap_fraction": 0.5,
}
