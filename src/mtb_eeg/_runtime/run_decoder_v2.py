#!/usr/bin/env python3
"""Decoder protocol v2 — paper-fidelity baseline protocol.

Data protocol (identical for every classifier):
  - unified ERD window 0.5-3.5 s (768 points @256 Hz) over the same cue-locked
    4 s trials (BCIC and OpenBMI are both cue-aligned; OpenBMI's official
    toolbox uses [750, 3500] ms, we use [500, 3500] ms)
  - identical immutable caches, splits, UIDs and seeds as protocol v1

Training protocol (per-method paper fidelity):
  - IFNet: AdamW(lr=2**-12, wd=0.01), batch 32; cross_session adds the
    paper's RTA augmentation (RandomCrop+CutMix+RandomErasing, m=5) and
    1000 epochs; zero_cal (large-sample) uses 600 epochs without RTA.
  - EEGNetRef: Adam(lr=1e-3), C1=128, batch 64/128, 500 epochs, no
    augmentation (its paper uses none).
  - both: run the full budget and restore the best validation-accuracy
    checkpoint (patience = epochs).

Protocol v1 results (full-window, 100-200 epochs, no augmentation) remain in
results_decoder_bcic22 / results_decoder_sm20 for the comparison.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import scipy
import sklearn
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import compute_task_metrics
from protocols.experiment_v2 import _stable_seed
from protocols.experiment_v3 import _classifier_kwargs, _reset_seed
from run_benchmark_v4 import _atomic_pickle_dump, _require_available_memory
from run_clean_cross_session import (
    _prepare_cache as _prepare_cross_session_cache,
    _stratified_session_split,
)
from utils.prepared_cache_v4 import (
    atomic_json_dump,
    atomic_save_array,
    load_array,
    sha256_file,
    sha256_json,
)

PIPELINE_REVISION = "decoder_v2_erd_window_paper_budget_v1"
ZERO_CAL_CACHE = Path("prepared_cache_v4")
CROSS_SESSION_CACHE = Path("prepared_cache_clean_cross_session_v1")
CLASSIFIERS = ("IFNet", "EEGNetRef")

WIN_START = 128      # 0.5 s @256 Hz (overridable via args)
WIN_POINTS = 768     # 3.0 s (overridable via args)


class _Window:
    """Per-classifier ERD window (samples @256 Hz)."""

    def __init__(self, start_s: float, end_s: float):
        self.start = int(round(start_s * 256))
        self.end = int(round(end_s * 256))
        self.points = self.end - self.start

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return X[..., self.start:self.end]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", choices=("zero_cal", "cross_session"), required=True,
    )
    parser.add_argument("--task", choices=("mi_bci", "openbmi_mi"), required=True)
    parser.add_argument("--classifier", choices=CLASSIFIERS, required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--subject")
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--window-start", type=float, default=0.5)
    parser.add_argument("--window-end", type=float, default=3.5)
    parser.add_argument("--no-rta", action="store_true",
                        help="disable RTA for IFNet cross_session (ablation)")
    parser.add_argument("--min-available-memory-gib", type=float, default=12.0)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--save-dir", type=Path)
    parser.set_defaults(verify_cache_hashes=True)
    parser.add_argument(
        "--skip-cache-hash-verification", dest="verify_cache_hashes",
        action="store_false", help="Diagnostic only",
    )
    return parser.parse_args()


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _code_identity(classifier_name: str) -> Dict[str, str]:
    paths = [
        PROJECT_ROOT / "classifiers" / "models.py",
        PROJECT_ROOT / "evaluation" / "metrics.py",
        PROJECT_ROOT / "run_decoder_v2.py",
    ]
    if classifier_name == "IFNet":
        paths.append(PROJECT_ROOT / "classifiers" / "external" / "ifnet.py")
    else:
        paths.append(
            PROJECT_ROOT / "classifiers" / "external" / "eegnet_ref.py",
        )
    return {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in paths
    }


def _runtime() -> Dict[str, Any]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "deterministic": True,
    }


def _hold_process_lock(path: Path):
    from mtb_eeg._runtime import file_lock as fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        handle.close()
        raise RuntimeError(f"Result shard already running: {path}") from error
    return handle


def _window(X: np.ndarray) -> np.ndarray:
    return WINDOW(X)


def _build_and_fit(
    classifier_name: str, kwargs: Dict[str, Any], X_fit: np.ndarray,
    y_fit: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    use_full_window_fit: bool,
) -> Tuple[Any, float]:
    _reset_seed(kwargs.pop("seed"))
    if classifier_name == "IFNet":
        from classifiers.external.ifnet import IFNetClassifier
        clf = IFNetClassifier(**kwargs)
    else:
        from classifiers.external.eegnet_ref import EEGNetRefClassifier
        clf = EEGNetRefClassifier(**kwargs)
    started = time.time()
    clf.fit(X_fit if use_full_window_fit else _window(X_fit), y_fit,
            _window(X_val), y_val)
    return clf, time.time() - started


def _classifier_setup(
    args: argparse.Namespace, X: np.ndarray, y: np.ndarray, device: str,
) -> Tuple[Dict[str, Any], bool]:
    """Return (kwargs, use_full_window_fit)."""
    epochs = args.epochs or {
        "cross_session": {"IFNet": 1000, "EEGNetRef": 500},
        "zero_cal": {"IFNet": 600, "EEGNetRef": 500},
    }[args.protocol][args.classifier]
    base = {
        "n_channels": X.shape[1],
        "n_timepoints": WINDOW.points,
        "n_classes": len(np.unique(y)),
        "device": device,
    }
    if args.classifier == "IFNet":
        use_rta = args.protocol == "cross_session" and not args.no_rta
        kwargs = {
            **base,
            "lr": 2.0 ** -12,
            "weight_decay": 0.01,
            "batch_size": args.batch_size or 32,
            "epochs": epochs,
            "patience": epochs,  # run the full budget
            "rta_m": 5 if use_rta else 0,
            "rta_crop_points": WINDOW.points,
        }
        # with RTA the fit input stays full-length so RandomCrop has room
        return kwargs, use_rta
    kwargs = {
        **base,
        "lr": 1e-3,
        "C1": 128,
        "batch_size": args.batch_size or (
            128 if args.protocol == "zero_cal" else 64),
        "epochs": epochs,
        "patience": 50,
    }
    return kwargs, False


def _fit_and_evaluate(
    classifier_name: str, kwargs: Dict[str, Any], X_fit: np.ndarray,
    y_fit: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray, use_full_window_fit: bool,
) -> Tuple[Any, Dict[str, Any], float]:
    clf, training_seconds = _build_and_fit(
        classifier_name, kwargs, X_fit, y_fit, X_val, y_val,
        use_full_window_fit,
    )
    prediction = clf.predict(_window(X_test))
    probability = clf.predict_proba(_window(X_test))
    metrics = compute_task_metrics(y_test, prediction, probability)
    return clf, metrics, training_seconds


# ---------------------------------------------------------------------------
# zero_cal
# ---------------------------------------------------------------------------

def _run_zero_cal(args: argparse.Namespace) -> None:
    from mtb_eeg._runtime import file_lock as fcntl

    cache_root = args.cache_dir or (
        ZERO_CAL_CACHE / args.task / "formal_m5_0db_cache_v1"
    )
    fold_dir = cache_root / "folds" / f"fold_{args.fold}"
    fold_manifest = _read_json(fold_dir / "manifest.json")
    if fold_manifest.get("status") != "data_complete":
        raise RuntimeError(f"Prepared fold data incomplete: {fold_dir}")
    if fold_manifest.get("task") != args.task:
        raise ValueError("Prepared cache task mismatch")
    arrays = fold_manifest["arrays"]
    get = lambda name: load_array(
        fold_dir, arrays[name], verify_hash=args.verify_cache_hashes,
    )
    X_fit, y_fit = get("fit_clean"), get("fit_labels")
    X_val, y_val = get("validation_clean"), get("validation_labels")
    X_test, y_test = get("test_clean"), get("test_labels")
    device = f"cuda:{args.gpu}"
    kwargs, use_full = _classifier_setup(args, X_fit, y_fit, device)
    seed = _stable_seed(
        int(fold_manifest["plan"]["fold_seed"]), args.classifier,
        "frozen_clean",
    )
    kwargs["seed"] = seed
    dependency = {
        "pipeline_revision": PIPELINE_REVISION,
        "protocol": "zero_cal",
        "task": args.task,
        "fold": args.fold,
        "fold_content_sha256": fold_manifest.get("fold_content_sha256"),
        "source_fold_content_sha256": fold_manifest.get(
            "source_fold_content_sha256",
        ),
        "montage_revision": fold_manifest.get("montage_revision"),
        "channels": fold_manifest.get("channels"),
        "window": [args.window_start, args.window_end],
        "classifier": args.classifier,
        "fit_sha256": arrays["fit_clean"]["sha256"],
        "validation_sha256": arrays["validation_clean"]["sha256"],
        "test_sha256": arrays["test_clean"]["sha256"],
        "classifier_kwargs": {
            k: v for k, v in kwargs.items() if k not in ("device", "seed")
        },
        "seed": int(seed),
        "code_sha256": _code_identity(args.classifier),
        "runtime": _runtime(),
    }
    dependency_sha256 = sha256_json(dependency)
    save_root = args.save_dir or Path("results_decoder_v2")
    result_dir = save_root / args.task / f"fold_{args.fold}" / args.classifier
    result_dir.mkdir(parents=True, exist_ok=True)
    lock = _hold_process_lock(result_dir / ".run.lock")
    manifest_path = result_dir / "manifest.json"
    if manifest_path.is_file():
        raise ValueError(f"Result already exists: {manifest_path}")
    clf, metrics, training_seconds = _fit_and_evaluate(
        args.classifier, kwargs, X_fit, y_fit, X_val, y_val, X_test, y_test,
        use_full,
    )
    checkpoint = _atomic_pickle_dump(clf, result_dir / "classifier.pkl")
    manifest = {
        "status": "complete",
        "dependency": dependency,
        "dependency_sha256": dependency_sha256,
        "metrics": metrics,
        "n_fit": int(len(y_fit)),
        "n_validation": int(len(y_val)),
        "n_test": int(len(y_test)),
        "training_seconds": training_seconds,
        "best_epoch": getattr(clf, "best_epoch_", None),
        "best_validation_score": getattr(clf, "best_val_score_", None),
        "checkpoint": checkpoint,
        "completed_at": datetime.now().isoformat(),
    }
    atomic_json_dump(manifest, manifest_path)
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    lock.close()
    print(
        f"complete protocol=zero_cal task={args.task} fold={args.fold} "
        f"classifier={args.classifier} "
        f"balanced_accuracy={metrics['balanced_accuracy']:.6f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# cross_session
# ---------------------------------------------------------------------------

def _run_cross_session(args: argparse.Namespace) -> None:
    from mtb_eeg._runtime import file_lock as fcntl

    cache_root = args.cache_dir or CROSS_SESSION_CACHE
    arrays, cache_manifest = _prepare_cross_session_cache(
        args.task, args.subject, cache_root, args.verify_cache_hashes,
    )
    X1 = np.asarray(arrays["session1_clean"])
    y1 = np.asarray(arrays["session1_labels"])
    uid1 = np.asarray(arrays["session1_uid"])
    X2 = np.array(arrays["session2_clean"], dtype=np.float32, copy=True)
    y2 = np.asarray(arrays["session2_labels"])
    if set(uid1.tolist()) & set(arrays["session2_uid"].tolist()):
        raise AssertionError("Session leakage detected in trial UIDs")
    fit_idx, validation_idx = _stratified_session_split(
        y1, 0.2, args.split_seed,
    )
    device = f"cuda:{args.gpu}"
    kwargs, use_full = _classifier_setup(args, X1, y1, device)
    kwargs["seed"] = args.model_seed
    dependency = {
        "pipeline_revision": PIPELINE_REVISION,
        "protocol": "cross_session",
        "task": args.task,
        "subject": args.subject,
        "classifier": args.classifier,
        "implementation_variant": (
            "official_ifnet_v1" if args.classifier == "IFNet"
            else "project_reference_wrapper"
        ),
        "window": [args.window_start, args.window_end],
        "rta": bool(kwargs.get("rta_m", 0) > 0),
        "montage_revision": cache_manifest.get("montage_revision"),
        "channels": cache_manifest.get("channels"),
        "model_seed": args.model_seed,
        "split_seed": args.split_seed,
        "validation_fraction": 0.2,
        "cache_identity": cache_manifest.get("identity"),
        "joint_contract_sha256": cache_manifest.get("joint_contract_sha256"),
        "session1_sha256": cache_manifest["arrays"]["session1_clean"]["sha256"],
        "session2_sha256": cache_manifest["arrays"]["session2_clean"]["sha256"],
        "classifier_kwargs": {
            k: v for k, v in kwargs.items() if k not in ("device", "seed")
        },
        "code_sha256": _code_identity(args.classifier),
        "runtime": _runtime(),
    }
    dependency_sha256 = sha256_json(dependency)
    save_root = args.save_dir or Path("results_decoder_v2")
    result_dir = (
        save_root / args.task / args.subject / args.classifier
        / f"seed_{args.model_seed}"
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    lock = _hold_process_lock(result_dir / ".run.lock")
    manifest_path = result_dir / "manifest.json"
    if manifest_path.is_file():
        raise ValueError(f"Result already exists: {manifest_path}")
    X_fit, y_fit = X1[fit_idx], y1[fit_idx]
    X_val, y_val = X1[validation_idx], y1[validation_idx]
    clf, metrics, training_seconds = _fit_and_evaluate(
        args.classifier, kwargs, X_fit, y_fit, X_val, y_val, X2, y2,
        use_full,
    )
    records = {
        "fit_indices": atomic_save_array(
            fit_idx.astype(np.int64), result_dir / "fit_indices.npy",
        ),
        "validation_indices": atomic_save_array(
            validation_idx.astype(np.int64),
            result_dir / "validation_indices.npy",
        ),
        "y_pred": atomic_save_array(
            clf.predict(_window(X2)).astype(np.int64),
            result_dir / "y_pred.npy",
        ),
        "y_proba": atomic_save_array(
            clf.predict_proba(_window(X2)).astype(np.float32),
            result_dir / "y_proba.npy",
        ),
        "y_true": atomic_save_array(
            y2.astype(np.int64), result_dir / "y_true.npy",
        ),
    }
    checkpoint = _atomic_pickle_dump(clf, result_dir / "classifier.pkl")
    manifest = {
        "status": "complete",
        "dependency": dependency,
        "dependency_sha256": dependency_sha256,
        "metrics": metrics,
        "n_fit": int(len(fit_idx)),
        "n_validation": int(len(validation_idx)),
        "n_test": int(len(y2)),
        "training_seconds": training_seconds,
        "best_epoch": getattr(clf, "best_epoch_", None),
        "best_validation_score": getattr(clf, "best_val_score_", None),
        "arrays": records,
        "checkpoint": checkpoint,
        "completed_at": datetime.now().isoformat(),
    }
    atomic_json_dump(manifest, manifest_path)
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    lock.close()
    print(
        f"complete protocol=cross_session task={args.task} "
        f"subject={args.subject} seed={args.model_seed} "
        f"classifier={args.classifier} "
        f"balanced_accuracy={metrics['balanced_accuracy']:.6f}",
        flush=True,
    )


def main() -> None:
    global WINDOW
    args = parse_args()
    WINDOW = _Window(args.window_start, args.window_end)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    _require_available_memory(args.min_available_memory_gib)
    if args.protocol == "zero_cal":
        if args.fold is None:
            raise ValueError("--fold is required for zero_cal")
        _run_zero_cal(args)
    else:
        if args.subject is None:
            raise ValueError("--subject is required for cross_session")
        _run_cross_session(args)


if __name__ == "__main__":
    main()
