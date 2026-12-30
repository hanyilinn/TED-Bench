"""Portable DEAP helpers shared by the historical evaluator and v3."""
import numpy as np
from pathlib import Path
from mtb_eeg.config import MTBConfig


def context(config=None):
    from mtb_eeg._runtime.deap.prepare_data_DEAP import EVAL
    config = config or MTBConfig.from_env()
    return {"subjects": dict.fromkeys(EVAL),
            "source_root": config.cache_root / "deap",
            "noise_root": config.resolve_noise_dir()}


def runtime(registry, gpu):
    import torch
    from mtb_eeg._runtime.deap import run_emotion_deap_v1 as base
    device = "cpu" if str(gpu) == "cpu" or not torch.cuda.is_available() else f"cuda:{gpu}"
    return base, Path(registry["source_root"]), torch.device(device)


def assert_splits(folds):
    if len(folds) != 5:
        raise ValueError("Expected five folds")
    tests = []
    for fold in folds:
        sets = []
        for key in ("train_idx", "val_idx", "test_idx"):
            ids = fold[key]
            if not ids or len(ids) != len(set(ids)):
                raise ValueError("Empty or duplicate split")
            sets.append(set(ids))
        if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
            raise ValueError("Trial leakage")
        if set.union(*sets) != set(range(40)):
            raise ValueError("Missing trials")
        tests.extend(fold["test_idx"])
    if sorted(tests) != list(range(40)):
        raise ValueError("Test coverage differs")


def metric(logits, labels):
    from sklearn.metrics import f1_score, accuracy_score
    if logits.shape != (len(labels), 15, 2) or not np.isfinite(logits).all():
        raise ValueError("Invalid logits")
    pred = logits.mean(axis=1).argmax(axis=1)
    return {
        "macro_f1": float(f1_score(labels, pred, labels=[0, 1], average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, pred)),
        "n_trials": len(labels),
    }
