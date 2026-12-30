"""End-to-end smoke test for all 11 core published neural EEG denoisers.

Verifies for every model in CORE_11_MODELS:
  1. Pretrained EEGdenoiseNet weight loading (EOG, EMG, ECG, motion)
  2. Zero-shot inference on [2, 4, 1000] @ 250 Hz (resampling + passband + OLA)
  3. 3-step blind task-domain fine-tuning with MSE + complex spectral loss
  4. Fine-tuned inference & finite output validation
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_factory import (
    CORE_11_MODELS,
    TASK_COMPLEX_BANDS_HZ,
    TASK_PASSBANDS_HZ,
    build_zeroshot_denoiser,
    finetune_blind_denoiser,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--models", default="all")
    ap.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    ap.add_argument("--mtb-root", type=Path, default=package_root())
    args = ap.parse_args()

    models = list(CORE_11_MODELS) if args.models == "all" else [m.strip() for m in args.models.split(",")]
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    x_dummy = np.random.RandomState(0).randn(2, 4, 1000).astype(np.float32)

    def _dummy_batch(bs: int):
        rng = np.random.RandomState(42)
        c = rng.randn(bs, 512).astype(np.float32)
        n = c + 0.5 * rng.randn(bs, 512).astype(np.float32)
        return c, n

    for m in models:
        t0 = time.time()
        den_zs = build_zeroshot_denoiser(
            m, legacy_root=args.legacy_root, mtb_root=args.mtb_root, device=device,
            passband_hz=TASK_PASSBANDS_HZ["ssvep"], norm_mode="per_channel", ddim_steps=5,
        )
        y_zs = den_zs(x_dummy, sfreq=250.0, artifact_type="EOG", task="ssvep")
        assert y_zs.shape == x_dummy.shape and np.isfinite(y_zs).all()
        params = den_zs.count_parameters()
        del den_zs
        torch.cuda.empty_cache()

        den_ft, stats = finetune_blind_denoiser(
            m, _dummy_batch, legacy_root=args.legacy_root, mtb_root=args.mtb_root, device=device,
            passband_hz=TASK_PASSBANDS_HZ["ssvep"], norm_mode="trial_rms",
            spec_weight=0.25, spec_bands_hz=TASK_COMPLEX_BANDS_HZ["ssvep"],
            steps=3, seed=42, tag="SMOKE", ddim_steps=5,
        )
        y_ft = den_ft(x_dummy, sfreq=250.0, artifact_type="EOG", task="ssvep")
        assert y_ft.shape == x_dummy.shape and np.isfinite(y_ft).all()
        del den_ft
        torch.cuda.empty_cache()
        print(f"[SMOKE OK] {m:14s} params={params:>10,} loss={stats['final_ema_loss']:.4f} t={time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
