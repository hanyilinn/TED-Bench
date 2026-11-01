#!/usr/bin/env python3
"""Offline full-subject LOSO evaluation of the saved SSVEPformer checkpoints.

Each LOSO shard checkpoint in results_ssvep_artifact_eval_win1p0_loso was trained
on every *other* subject; decoding the left-out subject's FULL trials (all
blocks) reproduces the paper's inter-subject evaluation. For the 40-class
Benchmark the reported SSVEPformer @1 s mean is 80.40 % (Chen et al. 2023,
Dataset 2); BETA has no paper anchor (new scenario).

  python scripts/eval_ssvepformer_loso_fullsubject.py --task ssvep_bench [--subjects S01 ..]

Read-only w.r.t. the result trees (inference only; nothing is written).
Interpreter: /usr/local/anaconda3/bin/python.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import prepare_ssvep_cache_v1 as ssvep_prep  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("ssvep_bench", "ssvep_beta"), required=True)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--root", type=Path,
                        default=PROJECT_ROOT / "results_ssvep_artifact_eval_win1p0_loso")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "prepared_cache_ssvep_v1")
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args()


def _subject_ids(n: int) -> list[str]:
    return [f"S{i:02d}" for i in range(1, n + 1)]


def _acc(pred: np.ndarray, y: np.ndarray) -> float:
    return float((pred == y).mean())


def main() -> None:
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    device = f"cuda:{args.gpu}"

    all_ids = _subject_ids(ssvep_prep.N_SUBJECTS[args.task])
    targets = all_ids if args.subjects is None else list(args.subjects)
    accs = []
    for subject in targets:
        result_dir = args.root / args.task / "cross_block" / subject
        ckpt = result_dir / "classifier_checkpoints" / "frozen_clean" / "none" / "SSVEPformer" / "classifier.pkl"
        if not ckpt.is_file():
            print(f"skip {subject}: no checkpoint", flush=True)
            continue
        import pickle
        with open(ckpt, "rb") as fh:
            clf = pickle.load(fh)
        if clf.device != device:
            clf._model.to(device)
            clf.device = device
        arrays, _ = ssvep_prep.load_subject_cache(
            args.task, subject, args.cache_dir, verify=True
        )
        X = np.asarray(arrays["trials_clean"], dtype=np.float32)
        y = np.asarray(arrays["labels"], dtype=np.int64)
        pred = clf.predict(X)
        acc = _acc(pred, y)
        accs.append(acc)
        print(f"LOSO_FULL task={args.task} subject={subject} acc={acc:.4f} n_trials={len(y)}",
              flush=True)
        clf._model.to("cpu")
        clf.device = "cpu"
        torch.cuda.empty_cache()
    if accs:
        print(f"LOSO_FULL mean_acc={np.mean(accs):.4f} std={np.std(accs):.4f} n={len(accs)}")


if __name__ == "__main__":
    main()
