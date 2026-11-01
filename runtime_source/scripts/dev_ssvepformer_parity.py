#!/usr/bin/env python3
"""SSVEPformer inter-subject LOSO dev-parity probe (not part of the benchmark grid).

Validates the torch port against the paper's reported LOSO anchor before the full
105-shard queue runs:

  Chen et al. 2023, Dataset 2 (40-class Benchmark), SSVEPformer @1 s = 80.40 %
  (mean over subjects of leave-one-subject-out accuracy on the subject's *full*
  trials). keras-io reproduces the Dataset-1 number (84.04->84.11 @12 class);
  Dataset 2 has no public code, so this probe is our fidelity gate.

Decode geometry is the same single fixed window the paper uses on Dataset 2:
[stim_onset 0.5 s + latency 0.14 s, +1.0 s] = [0.64, 1.64] s from trial start.

Usage A (architecture sanity, fast): --n-pool 6 --epochs 25 --subject S01 ->
expect well above the 2.5 % chance even from a 6-subject pool. Pass
--n-sub-encoders 4 / --channel-mlp per_column_c2f to compare reference variants.

Usage B (full fidelity anchor): --subject S01 --epochs 100 (default) trains on the
34 remaining Benchmark subjects (8,160 trials) and reports the subject's
full-trial accuracy; run over a few subjects and compare the mean to 80.40.

Base python only (no keras/TF). Interpreter: /usr/local/anaconda3/bin/python.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from classifiers.task_specific.ssvepformer_torch import SSVEPformerClassifier
from run_ssvep_artifact_eval import _reset_seed  # noqa: E402  (seed idiom)
import prepare_ssvep_cache_v1 as ssvep_prep       # noqa: E402


def _subject_ids(n: int) -> list[str]:
    return [f"S{i:02d}" for i in range(1, n + 1)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("ssvep_bench", "ssvep_beta"), default="ssvep_bench")
    parser.add_argument("--subjects", nargs="+", default=None,
                        help="subjects to evaluate (default: all for --task); each is a fresh LOSO fold")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "prepared_cache_ssvep_v1")
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--n-pool", type=int, default=None,
                        help="limit LOSO training pool to the first N other subjects (smoke A)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n-sub-encoders", type=int, default=2)
    parser.add_argument("--channel-mlp", default="per_channel_f2f",
                        choices=("per_channel_f2f", "per_column_c2f"))
    parser.add_argument("--skip-cache-hash-verification",
                        dest="verify_cache_hashes", action="store_false")
    parser.set_defaults(verify_cache_hashes=True)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    device = f"cuda:{args.gpu}"

    n_subjects = ssvep_prep.N_SUBJECTS[args.task]
    all_ids = _subject_ids(n_subjects)
    if args.subjects is None:
        targets = all_ids
    else:
        for s in args.subjects:
            if s not in all_ids:
                raise ValueError(f"unknown subject {s} for {args.task}")
        targets = list(args.subjects)

    accs = []
    for target in targets:
        arrays, _ = ssvep_prep.load_subject_cache(
            args.task, target, args.cache_dir, verify=args.verify_cache_hashes
        )
        X_target = np.asarray(arrays["trials_clean"], dtype=np.float32)
        y_target = np.asarray(arrays["labels"], dtype=np.int64)

        pool_ids = [s for s in all_ids if s != target]
        if args.n_pool is not None:
            pool_ids = pool_ids[: args.n_pool]
        pool_X, pool_y = [], []
        for sid in pool_ids:
            a, _ = ssvep_prep.load_subject_cache(
                args.task, sid, args.cache_dir, verify=args.verify_cache_hashes
            )
            pool_X.append(np.asarray(a["trials_clean"], dtype=np.float32))
            pool_y.append(np.asarray(a["labels"], dtype=np.int64))
        # BETA mixes short (S1-15, 768) and long (S16-70, 1024) trial lengths; the
        # SSVEPformer only reads the [0.64, 1.64] s window, interior to both, so
        # truncate each pool subject to the common minimum length (faithful pooling).
        pool_len = int(min(a.shape[2] for a in pool_X))
        X_pool = np.concatenate([a[:, :, :pool_len] for a in pool_X], axis=0)
        y_pool = np.concatenate(pool_y, axis=0)

        _reset_seed(args.model_seed)
        clf = SSVEPformerClassifier(
            n_channels=int(X_pool.shape[1]),
            n_classes=int(np.unique(y_pool).size),
            sfreq=256.0,
            crop_start_s=0.64,
            epochs=int(args.epochs),
            batch_size=128,
            n_sub_encoders=args.n_sub_encoders,
            channel_mlp=args.channel_mlp,
            device=device,
        )
        started = time.time()
        clf.fit(X_pool, y_pool, verbose=args.verbose)
        seconds = time.time() - started

        pred = clf.predict(X_target)
        acc = float((pred == y_target).mean())
        accs.append(acc)
        print(
            f"PARITY task={args.task} target={target} "
            f"pool={len(pool_ids)} train_trials={len(y_pool)} epochs={clf.epochs} "
            f"n_sub_encoders={clf.n_sub_encoders} channel_mlp={clf.channel_mlp} "
            f"acc_full_subject={acc:.4f} sec={seconds:.1f}",
            flush=True,
        )

    if len(accs) > 1:
        print(f"PARITY mean_acc={np.mean(accs):.4f} std={np.std(accs):.4f} n={len(accs)}")


if __name__ == "__main__":
    main()
