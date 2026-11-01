#!/usr/bin/env python3
"""Stage-1 (idea-2) per-part fine-tuning of a denoiser on the classifier-train
partition of one SEED dep part.

Loads the clean 256 Hz windows built by build_ft_corpus.py for part p
(corpus/seed/p{p}.npz: X_train / X_val), fine-tunes ONE base denoiser
(denoisers/checkpoints/{noise}_{model}_best.pkl) against its synthetic-noise
reconstruction (NoiseInjectorV2 random SNR, RMSprop lr=1e-5, best-val by MSE on
0 dB) via denoisers/finetune.finetune_one, and saves the best state to
denoisers/checkpoints_finetuned/emotion_seed_p{p}/{noise}_{model}_finetuned.pkl
-- so inference_finetuned.denoise_multichannel_ft(task_name='emotion_seed_p{p}')
resolves it (denoise_overlap_add(use_finetuned=True)).

The clean corpus is noise-agnostic: the same p{p}.npz is reused for every
(denoiser, noise) of that part.

Usage:
  cd emotion_libeer
  CUDA_VISIBLE_DEVICES=1 python3 stage1_idea2_ft/run_ft.py \
      --part 1 --den EEGDnet --noise EOG --epochs 15 --seed 20240904
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # emotion_libeer
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # project root

from denoisers.finetune import finetune_one

HERE = Path(__file__).resolve().parent
FT_ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise/denoisers/checkpoints_finetuned')
DENOISERS = ('EEGDnet', 'CT_DCENet')
NOISES = ('EOG', 'EMG')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--part', type=int, required=True)
    p.add_argument('--den', choices=list(DENOISERS), required=True)
    p.add_argument('--noise', choices=list(NOISES), required=True)
    p.add_argument('--dataset', choices=['seed', 'seediv'], default='seed')
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--seed', type=int, default=20240904)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args(argv)

    corp = HERE / 'corpus' / a.dataset / f'p{a.part}.npz'
    if not corp.exists():
        raise SystemExit(f'corpus not found: {corp} (run build_ft_corpus.py first)')
    z = np.load(corp)
    X_train, X_val = z['X_train'], z['X_val']
    print(f'[ft] part={a.part} den={a.den} noise={a.noise} '
          f'train={X_train.shape} val={X_val.shape} epochs={a.epochs} '
          f'lr={a.lr} seed={a.seed} device={a.device}', flush=True)

    task_name = f'emotion_seed_p{a.part}'
    save_dir = FT_ROOT / task_name
    t0 = time.time()
    out = finetune_one(
        a.den, a.noise, X_train, X_val,
        device=a.device, epochs=a.epochs, lr=a.lr,
        batch_size=a.batch_size, save_dir=save_dir, seed=a.seed,
        verbose=True,
    )
    if out is None:
        raise SystemExit(f'[ft] finetune_one returned None (failed) for '
                         f'{a.den}/{a.noise} part {a.part}')
    print(f'[ft] DONE part={a.part} den={a.den} noise={a.noise} '
          f'saved={out}  ({time.time() - t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
