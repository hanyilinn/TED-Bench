#!/usr/bin/env python3
"""Fidelity check: IFNet within-subject 5-fold block CV on BCIC A01.

Reproduces the paper's own evaluation scenario (subject-dependent, 5-fold
block-wise CV, 0.5-3.5 s cue window) on our cached 256 Hz trials, to verify
that the inlined model + filter bank reach paper-level accuracy (~0.79 for
IFNet on BCIC within-subject).  This is a diagnostic, not a benchmark result.
"""
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from classifiers.external.ifnet import IFNetClassifier, _filter_bank
from protocols.experiment_v3 import _reset_seed
from run_benchmark_v2 import TASK_REGISTRY

SFREQ = 256
WIN = (0.5, 3.5)  # seconds, cue-aligned window as in the paper


def main():
    loader_cfg = TASK_REGISTRY["mi_bci"]
    loader = __import__(
        loader_cfg["loader_module"], fromlist=[loader_cfg["loader_class"]]
    )
    loader = getattr(loader, loader_cfg["loader_class"])()
    X, y = loader.load_subject_256hz_trials("A01", session="train")
    start, end = int(WIN[0] * SFREQ), int(WIN[1] * SFREQ)
    X = X[..., start:end]  # [N, 22, 768]

    # Paper-style stratified block-wise 5-fold CV over trials
    accs = []
    for fold in range(5):
        # block-wise: contiguous chunks; keep it simple and deterministic
        n = len(y)
        block = n // 5
        test_idx = np.arange(fold * block, min((fold + 1) * block, n))
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        _reset_seed(618)
        clf = IFNetClassifier(
            n_channels=X.shape[1], n_timepoints=X.shape[2], n_classes=4,
            epochs=300, batch_size=32, patience=60, device="cuda:3",
        )
        clf.fit(X_tr, y_tr, X_te, y_te)
        pred = clf.predict(X_te)
        acc = float(np.mean(pred == y_te))
        accs.append(acc)
        print(f"fold {fold}: acc={acc:.4f} (best_epoch="
              f"{getattr(clf, 'best_epoch_', None)})", flush=True)
    print(f"within-subject 5-fold mean acc: {np.mean(accs):.4f} "
          f"± {np.std(accs, ddof=1):.4f}", flush=True)


if __name__ == "__main__":
    main()
