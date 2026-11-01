#!/usr/bin/env python3
"""One SEED-adapted denoiser shared across parts, instead of one per part.

Motivation
----------
The per-part arm (finetune_featpres.py) adapts a denoiser on the classifier-TRAIN
windows of a single part: 1004 train + 352 val.  Those 1004 windows are one
subject-session and nothing else, and the arm is asked to build a denoiser out
of them alone.

An earlier version of this docstring justified the arm below by saying those
1004 windows are only "~4 steps/epoch, ~60 gradient steps in 15 epochs".  That
was wrong by 61x -- `_prepare_batch` reshapes to one row per (window, channel),
so it is 244 batches/epoch and 3,660 steps per 15-epoch task, measured.  The arm
is not step-starved.  What it is, is narrow.

This trains ONE denoiser per (model, noise) on a union of many parts' train+val
windows -- 45x the data if the budget allows, and correspondingly more gradient
steps at the same epoch count.

Protocol (the red line)
-----------------------
A part is a (session, subject) cell, and its train/val partition never contains
its own test trials; nor does any other part's train partition.  So a denoiser
trained on the union has seen no test trial of any part, and applying it to
every part's test trials is legitimate under the same rule the per-part arm
follows.

What changes is the CLAIM, and both must be reported: this is a shared
SEED-adapted denoiser, the per-part arm is per-part adaptation.  The published
grid denoisers remain the third reference, having seen no SEED at all.

Window budget
-------------
The union is 45 x 1356 = 61020 windows (~7.7 GB).  Cost is linear in window
count -- EEGDnet measured ~43 s/epoch at 1004 windows -- so training on the whole
union would be ~32 min/epoch, i.e. ~8 h per (model, noise) at 15 epochs.  The
budget is therefore explicit: `--max-windows` caps the union and the sample is
taken *strided within each part*, so every part and every trial of it is
represented instead of the union being dominated by whichever parts sort first.

Checkpoints land in `checkpoints_finetuned/emotion_seed_shared_<tag>/`, i.e. in
the same root as the per-part ones but under a name no part can collide with.
Materialising features against them needs a matching lookup in
prep_ft_features.py.

Usage
-----
  CUDA_VISIBLE_DEVICES=0 python3 finetune_shared.py \
      --models EEGDnet --noise-types EOG EMG ECG motion \
      --parts $(seq 1 45) --max-windows 16000 --epochs 25 --tag sh16k
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))        # stage1_idea2_ft
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'denoisers'))

from ft_common import train_one

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]


def sample_strided(X: np.ndarray, k: int, rng: np.random.Generator,
                   jitter: bool = True) -> np.ndarray:
    """k windows spread across all of X, not the first k.

    Windows of a part arrive in trial order, so a prefix would be one or two
    trials.  A strided pick spans every trial; the optional sub-window jitter
    stops every part contributing windows at the same offsets.
    """
    n = X.shape[0]
    if k >= n:
        return X
    idx = np.linspace(0, n - 1, k).astype(np.int64)
    if jitter:
        span = max(1, n // k)
        off = rng.integers(0, span, size=k)
        idx = np.clip(idx + off - span // 2, 0, n - 1)
    return X[np.sort(np.unique(idx))]


def build_union(corpus_root: Path, dataset: str, parts, max_windows: int,
                seed: int):
    """Concatenate a strided, balanced subsample of every part's corpus."""
    avail = [p for p in parts
             if (corpus_root / dataset / f'p{p}.npz').exists()]
    missing = sorted(set(parts) - set(avail))
    if missing:
        raise SystemExit(f'[sh] refusing to train on a partial union; no corpus '
                         f'for parts {missing}')
    if not avail:
        raise SystemExit('[sh] no corpora found')
    per = max(1, max_windows // len(avail))
    per_val = max(64, per // 4)
    rng = np.random.default_rng(seed)
    Xs, Vs = [], []
    for p in avail:
        z = np.load(corpus_root / dataset / f'p{p}.npz')
        Xs.append(sample_strided(z['X_train'], per, rng))
        Vs.append(sample_strided(z['X_val'], per_val, rng, jitter=False))
        print(f'[sh] part {p}: train {Xs[-1].shape[0]} / val {Vs[-1].shape[0]}',
              flush=True)
    X = np.concatenate(Xs, axis=0)
    V = np.concatenate(Vs, axis=0)
    print(f'[sh] union: {len(avail)} parts -> train {X.shape} val {V.shape} '
          f'({X.shape[0] / 1004:.1f}x the 1004-window per-part train set)',
          flush=True)
    return X, V, len(avail)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=['seed', 'seediv'], default='seed')
    ap.add_argument('--parts', type=int, nargs='+',
                    default=list(range(1, 46)))
    ap.add_argument('--models', nargs='+', default=['EEGDnet'])
    ap.add_argument('--noise-types', nargs='+',
                    default=['EOG', 'EMG', 'ECG', 'motion'])
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lam-band', type=float, default=0.05)
    ap.add_argument('--lam-id', type=float, default=1.0)
    ap.add_argument('--band-weights', type=float, nargs=5,
                    default=[1.0, 1.0, 1.0, 1.0, 1.0])
    ap.add_argument('--max-windows', type=int, default=16000,
                    help='cap on the union train set; strided per part')
    ap.add_argument('--tag', default='sh16k')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--corpus-root', type=Path, default=None)
    ap.add_argument('--ckpt-root', type=Path, default=None)
    ap.add_argument('--seed', type=int, default=20240904)
    a = ap.parse_args(argv)

    corpus_root = a.corpus_root or (HERE / 'corpus')
    ckpt_root = a.ckpt_root or (PROJ / 'denoisers' / 'checkpoints_finetuned')
    save_dir = ckpt_root / f'emotion_{a.dataset}_shared_{a.tag}'
    save_dir.mkdir(parents=True, exist_ok=True)

    X, V, n_parts = build_union(corpus_root, a.dataset, a.parts,
                               a.max_windows, a.seed)

    for model_name in a.models:
        for noise_type in a.noise_types:
            out_path = save_dir / f'{noise_type}_{model_name}_finetuned.pkl'
            if out_path.exists():
                print(f'[sh] skip existing {out_path}', flush=True)
                continue
            # Same seeding rule as the per-part arm except that there is no part
            # index: one checkpoint per (model, noise) rather than per part.
            #
            # crc32, not hash(): the builtin hash of a str/tuple is salted by
            # PYTHONHASHSEED, so it differs between processes and a restarted run
            # would silently train a different denoiser than the one it is
            # resuming.  The per-part arm has that flaw (finetune_featpres.py);
            # it is harmless there only because a task is short enough to finish
            # in one go and the checkpoint is skipped when it exists.
            stable = zlib.crc32(f'{model_name}/{noise_type}'.encode()) % 997
            seed = a.seed + stable
            print(f'[sh] training {model_name}/{noise_type} on {X.shape[0]} '
                  f'windows from {n_parts} parts (epochs={a.epochs})',
                  flush=True)
            t0 = time.time()
            best, secs = train_one(
                X, V, model_name, noise_type, seed=seed, epochs=a.epochs,
                lr=a.lr, batch_size=a.batch_size, lam_band=a.lam_band,
                lam_id=a.lam_id, band_weights=a.band_weights,
                device=a.device, out_path=out_path, label='shared')
            print(f'[sh] {model_name}/{noise_type}: best_val={best:.5f} '
                  f'in {secs:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
