#!/usr/bin/env python3
"""DEV-ONLY numeric parity checks for the SSVEP decoders. Never used by the runner.

Subcommands
-----------
fbcca     -- compare FBCCA@250 on the native .mat (no resample / no [1,100] band)
             against FBCCA@256 on the pipeline clean cache for the *same* test
             trials (last block). Goal: windowed accuracy within ~1.5 pp and a
             large majority-agreement, isolating resample + bandpass distortion.
cnnformer -- (added when the torch port is ready) cross-block MC-window parity of
             the torch port vs the .h5 Keras checkpoints (~86%@1.0 range), which
             is a diagnostic only.

Run e.g.:
  python scripts/dev_ssvep_parity.py fbcca --dataset ssvep_bench --subjects 1 5 10
  python scripts/dev_ssvep_parity.py fbcca --dataset ssvep_beta --subjects 1 16 70
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import prepare_ssvep_cache_v1 as prep
from classifiers.task_specific.ssvep_fbcca import FBCCAClassifier
from tasks.ssvep import loader as ssvep

# Offline engine mirrors /tmp/ssvep_eval.py at 250 Hz on the native montage.
MONTAGE9 = ssvep.MONTAGE_ROWS
WINDOWS_S = (0.5, 1.0, 1.5)


def _native_last_block_fbcca(dataset: str, subject: int, window_s: float):
    """FBCCA@250 predictions on the last block of the raw .mat trials."""
    if dataset == "ssvep_bench":
        raw, freqs = ssvep.load_bench_subject(subject)   # (64,1500,40,6)
        X = raw[MONTAGE9, :, :, -1]                      # (9,1500,40) test block
        fs = 250.0
    else:
        eeg, freqs, _ = ssvep.load_beta_subject(subject)  # (64,T,4,40)
        X = eeg[MONTAGE9, :, -1, :]                       # (9,T,40) test block
        fs = 250.0
    # Full-length trials: the classifier slices its own window internally.
    trials = np.transpose(X, (2, 0, 1))                    # (40,9,T)
    clf = FBCCAClassifier(freqs=freqs, window_s=window_s, sfreq=fs)
    return clf.predict(trials)


def _cache_last_block_fbcca(dataset: str, subject: int, window_s: float, cache_root: Path):
    """FBCCA@256 predictions on the pipeline clean cache (same trials)."""
    arrays, manifest = prep.load_subject_cache(dataset, f"S{subject:02d}", cache_root, verify=True)
    block_ids = np.asarray(arrays["block_ids"])
    test = block_ids == block_ids.max()
    trials = np.asarray(arrays["trials_clean"][test], dtype=np.float32)
    clf = FBCCAClassifier(freqs=manifest["freqs"], window_s=window_s, sfreq=256.0)
    return clf.predict(trials)


def run_fbcca(dataset: str, subjects, cache_root: Path) -> None:
    print(f"== FBCCA 250-native vs 256-cache parity: {dataset} ==")
    total_pp = 0.0
    n = 0
    worst = ("", 0.0)
    for subj in subjects:
        for ws in WINDOWS_S:
            gt = np.arange(40)
            pred250 = _native_last_block_fbcca(dataset, subj, ws)
            pred256 = _cache_last_block_fbcca(dataset, subj, ws, cache_root)
            acc250 = float((pred250 == gt).mean())
            acc256 = float((pred256 == gt).mean())
            agreement = float((pred250 == pred256).mean())
            diff_pp = abs(acc250 - acc256) * 100
            total_pp += diff_pp
            n += 1
            if diff_pp > worst[1]:
                worst = (f"S{subj}@{ws}s", diff_pp)
            print(
                f"  S{subj:02d} {ws:3.1f}s  acc250={acc250*100:5.1f}%  "
                f"acc256={acc256*100:5.1f}%  |diff|={diff_pp:4.1f}pp  "
                f"pred-agree={agreement*100:4.1f}%"
            )
    print(f"  mean |acc diff| = {total_pp/max(n,1):.2f} pp (worst {worst[0]}: {worst[1]:.2f} pp)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fbcca",):
        p = sub.add_parser(name)
        p.add_argument("--dataset", choices=("ssvep_bench", "ssvep_beta"), required=True)
        p.add_argument("--subjects", nargs="+", type=int, required=True)
        p.add_argument("--cache-dir", type=Path, default=Path("prepared_cache_ssvep_v1"))
    args = parser.parse_args()
    run_fbcca(args.dataset, args.subjects, args.cache_dir)


if __name__ == "__main__":
    main()
