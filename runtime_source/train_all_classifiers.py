#!/usr/bin/env python3
"""
LEGACY — NOT USED BY THE BENCHMARK.  Keep for reference only.

This script predates run_benchmark_v2.py and is orphaned:
  - Nothing loads classifiers/trained_models/*.pkl. Protocol A_v2 trains the
    classifier from scratch on each fold's clean data (protocols/experiment_v2.py
    -> _safe_fit), so these saved models are never consumed.
  - Its TASK_CONFIG drifts from run_benchmark_v2.py::TASK_REGISTRY: mi_bci uses
    n_timepoints=512 here vs 1024 (complete 4 s trial) in the benchmark; epilepsy
    uses n_ch=22 here vs the loader's real 18-channel shared montage; the
    classifier set and training hyper-parameters also differ. The mi_bci path is
    additionally shape-mismatched (250 Hz 1000-sample trials fed to 512-sample
    models) and would crash.

Do not reuse its outputs as benchmark classifiers. If pre-trained classifiers
are ever wanted, rewrite this to produce fold-specific models and load them
from the protocol.

Usage (historical):
    python train_all_classifiers.py --task mi_bci --gpu 0
    python train_all_classifiers.py --task all --gpu 0,1,2,3  # one GPU per task
"""
import sys, os, argparse, time, pickle, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import torch

_PROJ_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJ_ROOT))

from classifiers.models import get_classifier

# General-purpose decoders used across ALL tasks
COMMON_CLASSIFIERS = ["EEGNetRef", "DeepConvNet", "FBCNet", "Conformer", "DBConformer"]

TASK_CONFIG = {
    "mi_bci":   {"module": "tasks.mi_bci.loader",   "class": "BCIC2aLoader",    "sfreq": 250,  "n_ch": 22, "n_cls": 4,  "cv": "loso",  "n_timepoints": 512},
    "emotion":  {"module": "tasks.emotion.loader",   "class": "DEAPLoader",      "sfreq": 128,  "n_ch": 32, "n_cls": 2,  "cv": "loso",  "n_timepoints": 512},
    "sleep":    {"module": "tasks.sleep.loader",     "class": "SleepEDFxLoader", "sfreq": 100,  "n_ch": 2,  "n_cls": 5,  "cv": "kfold", "n_timepoints": 7680},
    "epilepsy": {"module": "tasks.epilepsy.loader",  "class": "CHBMITLoader",    "sfreq": 256,  "n_ch": 22, "n_cls": 2,  "cv": "kfold", "n_timepoints": 512},
    "erp":      {"module": "tasks.erp.loader",       "class": "ERPBciLoader",    "sfreq": 2048, "n_ch": 40, "n_cls": 2,  "cv": "loso",  "n_timepoints": 512},
}

SAVE_DIR = _PROJ_ROOT / "classifiers" / "trained_models"


def load_task_data(task_name: str):
    """Get the data loader and CV splits for a task."""
    cfg = TASK_CONFIG[task_name]
    mod = __import__(cfg["module"], fromlist=[cfg["class"]])
    LoaderCls = getattr(mod, cfg["class"])
    loader = LoaderCls()
    return loader, cfg


def train_one_fold(clf, X_train, y_train, X_test, y_test, verbose=True):
    """Train and evaluate one fold. Returns (model_state, accuracy)."""
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred = clf.predict(X_test)
    acc = np.mean(y_pred == y_test)

    if verbose:
        print(f"    Trained in {train_time:.1f}s, Test acc={acc:.4f}")

    # Extract model state
    if hasattr(clf, '_model') and clf._model is not None:
        state = {k: v.cpu().clone() for k, v in clf._model.state_dict().items()}
    elif hasattr(clf, '_filters'):
        state = {'filters': clf._filters, 'lda_coef': clf._lda_coef,
                 'lda_intercept': clf._lda_intercept, 'classes': clf._classes}
    else:
        state = None

    return state, acc


def train_task(task_name: str, device: str = "cuda:0", max_train_windows: int = 15000):
    """Train all common classifiers on one task, save to disk."""
    print(f"\n{'='*60}")
    print(f" TRAIN: {task_name} on {device}")
    print(f"{'='*60}")

    loader, cfg = load_task_data(task_name)
    save_root = SAVE_DIR / task_name
    save_root.mkdir(parents=True, exist_ok=True)

    # Get CV splits
    if cfg["cv"] == "loso":
        splits = list(loader.loso_splits())
    else:
        splits = list(loader.subject_kfold_splits(n_folds=5))
    print(f"  CV splits: {len(splits)}")

    results = {}

    for clf_name in COMMON_CLASSIFIERS:
        print(f"\n  [{clf_name}]")

        if clf_name == "DBConformer" and cfg["n_timepoints"] > 2000:
            print(f"    SKIP: DBConformer doesn't support {cfg['n_timepoints']} timepoints")
            continue
        if clf_name == "FBCNet" and cfg["n_ch"] < 4:
            print(f"    SKIP: FBCNet needs >4 channels, got {cfg['n_ch']}")
            continue

        fold_accs = []
        for fold_idx, split_data in enumerate(splits):
            if cfg["cv"] == "loso":
                _, _, X_train, y_train, X_test, y_test = split_data
            else:
                fold_idx2, train_subs, test_subs, X_train, y_train, X_test, y_test, meta = split_data
                if fold_idx2 != fold_idx:
                    continue

            # Cap windows to avoid OOM
            if X_train.shape[0] > max_train_windows:
                idx = np.random.RandomState(42 + fold_idx).choice(
                    X_train.shape[0], max_train_windows, replace=False)
                X_train, y_train = X_train[idx], y_train[idx]
            if X_test.shape[0] > 3000:
                idx = np.random.RandomState(42 + fold_idx).choice(
                    X_test.shape[0], 3000, replace=False)
                X_test, y_test = X_test[idx], y_test[idx]

            # Build classifier
            kwargs = {
                "n_channels": cfg["n_ch"],
                "n_timepoints": cfg["n_timepoints"],
                "n_classes": cfg["n_cls"],
                "epochs": 80, "lr": 1e-3, "batch_size": 256,
                "device": device if device.startswith("cuda") else "cpu",
            }
            if clf_name == "DBConformer":
                kwargs["batch_size"] = 64
            if clf_name == "Conformer":
                kwargs["batch_size"] = 128

            clf = get_classifier(clf_name, **kwargs)
            state, acc = train_one_fold(clf, X_train, y_train, X_test, y_test)
            fold_accs.append(acc)

            # Save model
            if state is not None:
                fname = save_root / f"{clf_name}_fold{fold_idx}.pkl"
                with open(fname, "wb") as f:
                    pickle.dump(state, f)

            # Free GPU memory
            del clf
            torch.cuda.empty_cache()

        mean_acc = np.mean(fold_accs) if fold_accs else 0
        print(f"    AVG accuracy: {mean_acc:.4f} ± {np.std(fold_accs):.4f}")
        results[clf_name] = {"acc_mean": float(mean_acc), "acc_std": float(np.std(fold_accs)),
                             "n_folds": len(fold_accs)}

    # Save summary
    with open(save_root / "training_summary.json", "w") as f:
        import json
        json.dump(results, f, indent=2)

    print(f"\n  Models saved to {save_root}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", nargs="+", default=["mi_bci"],
                        choices=["mi_bci", "emotion", "sleep", "epilepsy", "erp", "all"])
    parser.add_argument("--gpu", type=str, default="0")
    args = parser.parse_args()

    tasks = list(TASK_CONFIG.keys()) if args.task == ["all"] else args.task
    gpus = [int(g.strip()) for g in args.gpu.split(",")]

    # Launch one GPU per task
    if len(gpus) > 1 and len(tasks) > 1:
        import subprocess
        procs = []
        for i, task in enumerate(tasks):
            gpu = gpus[i % len(gpus)]
            cmd = [sys.executable, __file__, "--task", task, "--gpu", str(gpu)]
            print(f"  [{task}] GPU {gpu}")
            procs.append(subprocess.Popen(cmd))
        for p in procs:
            p.wait()
    else:
        device = f"cuda:{gpus[0]}"
        for task in tasks:
            train_task(task, device)

    print("\nDone!")


if __name__ == "__main__":
    main()
