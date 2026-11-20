"""Layer 4: Runtime latency, throughput, peak memory, and parameter profiling."""
from __future__ import annotations

import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from mtb_eeg.denoiser.base import BaseDenoiser


def profile_denoiser(
    denoiser: BaseDenoiser,
    shape: Tuple[int, int, int] = (16, 22, 1024),
    sfreq: float = 256.0,
    artifact_type: str = "EOG",
    channel_names: Optional[Sequence[str]] = None,
    task: Optional[str] = "mi",
    warmup: int = 2,
    repeats: int = 5,
    seed: int = 20261102,
) -> Dict[str, object]:
    """Measure wall-clock inference latency, throughput, peak GPU memory, and params."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 15.0, size=shape).astype(np.float32)

    if denoiser.requires_calibration:
        cal = rng.normal(0.0, 10.0, size=(15, shape[1], shape[2])).astype(np.float32)
        denoiser.fit_calibration(cal, sfreq=sfreq, channel_names=channel_names)

    torch_mod = None
    cuda_active = False
    try:
        import torch

        torch_mod = torch
        cuda_active = torch.cuda.is_available()
    except ImportError:
        pass

    for _ in range(max(1, warmup)):
        _ = denoiser(x, sfreq=sfreq, artifact_type=artifact_type, channel_names=channel_names, task=task)
    if cuda_active and torch_mod is not None:
        torch_mod.cuda.synchronize()
        torch_mod.cuda.reset_peak_memory_stats()

    elapsed = []
    for _ in range(max(1, repeats)):
        if cuda_active and torch_mod is not None:
            torch_mod.cuda.synchronize()
        t0 = time.perf_counter()
        _ = denoiser(x, sfreq=sfreq, artifact_type=artifact_type, channel_names=channel_names, task=task)
        if cuda_active and torch_mod is not None:
            torch_mod.cuda.synchronize()
        elapsed.append(time.perf_counter() - t0)

    peak_mem_mb = None
    if cuda_active and torch_mod is not None:
        peak_mem_mb = float(torch_mod.cuda.max_memory_allocated() / (1024.0 ** 2))

    n_trials, n_ch, n_t = shape
    trial_sec = n_t / float(sfreq)
    mean_s = float(np.mean(elapsed))
    std_s = float(np.std(elapsed, ddof=1)) if len(elapsed) > 1 else 0.0
    params = denoiser.count_parameters()

    return {
        "model": denoiser.name,
        "mode": denoiser.mode,
        "spatial": denoiser.spatial,
        "causal": bool(denoiser.causal),
        "num_parameters": params,
        "num_parameters_m": None if params is None else float(params / 1e6),
        "input_shape": list(shape),
        "sfreq_hz": float(sfreq),
        "batch_time_ms_mean": mean_s * 1000.0,
        "batch_time_ms_std": std_s * 1000.0,
        "latency_ms_per_trial": (mean_s / n_trials) * 1000.0,
        "latency_ms_per_channel_sec": (mean_s / (n_trials * n_ch * trial_sec)) * 1000.0,
        "throughput_trials_per_sec": float(n_trials / max(mean_s, 1e-12)),
        "realtime_factor": float((mean_s / n_trials) / trial_sec),
        "peak_gpu_memory_mb": peak_mem_mb,
    }
