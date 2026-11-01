#!/usr/bin/env python3
"""GPU smoke: selected-only aware inference must match full-batch selection."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from denoisers.inference import clear_cache
from run_benchmark_v2 import DEFAULT_DENOISERS
from utils.denoising_windows import denoise_overlap_add


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--noise-type", default="EOG")
    parser.add_argument("--atol", type=float, default=2e-5)
    args = parser.parse_args()
    rng = np.random.RandomState(20260814)
    noisy = (rng.randn(3, 4, 1024) * 20.0).astype(np.float32)
    selected = np.array([0, 2], dtype=np.int64)
    device = f"cuda:{args.gpu}"
    for model in DEFAULT_DENOISERS:
        full = denoise_overlap_add(
            noisy, model, args.noise_type, "openbmi_mi", False, device,
            trial_batch_size=32,
        )
        subset = denoise_overlap_add(
            noisy[selected], model, args.noise_type, "openbmi_mi", False,
            device, trial_batch_size=32,
        )
        maximum = float(np.max(np.abs(full[selected] - subset)))
        if not np.allclose(full[selected], subset, rtol=1e-6, atol=args.atol):
            raise AssertionError(
                f"selected-only mismatch model={model} max_abs={maximum}"
            )
        print(f"selected_equivalence model={model} max_abs={maximum:.9g}")
        clear_cache()
    print("selected_equivalence status=passed")


if __name__ == "__main__":
    main()
