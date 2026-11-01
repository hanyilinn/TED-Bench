#!/usr/bin/env python3
"""One-epoch GPU smoke test for the enlarged OpenBMI classifier batches."""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from classifiers.models import get_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    device = f"cuda:{args.gpu}"
    rng = np.random.RandomState(20260814)
    X = rng.randn(160, 62, 1024).astype(np.float32)
    y = np.tile(np.arange(2, dtype=np.int64), 80)
    X_val, y_val = X[:32], y[:32]
    configurations = {
        "EEGNetRef": {
            "C1": 128, "epochs": 1, "lr": 1e-3, "batch_size": 144,
            "patience": 1,
        },
        "DeepConvNet": {
            "epochs": 1, "lr": 1e-3, "batch_size": 144, "patience": 1,
        },
        "FBCNet": {
            "epochs": 1, "lr": 1e-3, "batch_size": 72, "sfreq": 256,
            "patience": 1,
        },
    }
    for name, configuration in configurations.items():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        classifier = get_classifier(
            name, n_channels=62, n_timepoints=1024, n_classes=2,
            device=device, **configuration,
        )
        classifier.fit(X, y, X_val=X_val, y_val=y_val, verbose=False)
        peak_mib = torch.cuda.max_memory_allocated() / 1024.0 ** 2
        print(f"classifier_batch_smoke model={name} peak_allocated_mib={peak_mib:.1f}")
        if getattr(classifier, "_model", None) is not None:
            classifier._model.to("cpu")
        del classifier
        gc.collect()
    torch.cuda.empty_cache()
    print("classifier_batch_smoke status=passed")


if __name__ == "__main__":
    main()
