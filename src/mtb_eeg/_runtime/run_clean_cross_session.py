#!/usr/bin/env python3
"""Clean-only subject-dependent cross-session decoder validation.

Session 1 is the only development session.  A fixed stratified 80/20 split of
that session is used for fitting and checkpoint selection; session 2 remains
untouched until the final evaluation.  This runner is intentionally separate
from the formal denoising pipeline so an ongoing benchmark queue cannot be
silently changed by the clean-baseline validation.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import scipy
import sklearn
import torch
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import compute_task_metrics
from protocols.experiment_v3 import _classifier_kwargs, _train_one
from run_benchmark_v2 import TASK_REGISTRY
from run_benchmark_v41 import _atomic_pickle_dump, _predict_once
from utils.noise_injector_v2 import _apply_filter, _design_bandpass
from utils.prepared_cache_v4 import (
    atomic_json_dump,
    atomic_save_array,
    exclusive_lock,
    joint_record_hash,
    load_array,
    sha256_array,
    sha256_file,
    sha256_json,
)


PIPELINE_REVISION = "clean_cross_session_v1"
CLASSIFIERS = ("EEGNetRef", "DeepConvNet", "FBCNet")
TARGET_SFREQ = 256
OPENBMI_BLOCKS = ("EEG_MI_train", "EEG_MI_test")
IMPLEMENTATION_VARIANTS = {
    "EEGNetRef": "project_reference_wrapper",
    "DeepConvNet": "project_variant_temporal_kernel_5",
    "FBCNet": "project_variant_butterworth_filterbank",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("mi_bci", "openbmi_mi"), required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--classifier", choices=CLASSIFIERS, required=True)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--eegnet-batch-size", type=int, default=64)
    parser.add_argument("--deepconvnet-batch-size", type=int, default=64)
    parser.add_argument("--fbcnet-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument(
        "--cache-dir", type=Path,
        default=Path("prepared_cache_clean_cross_session_v1"),
    )
    parser.add_argument(
        "--save-dir", type=Path,
        default=Path("results_clean_cross_session_v1"),
    )
    parser.add_argument("--min-available-memory-gib", type=float, default=12.0)
    parser.set_defaults(verify_cache_hashes=True)
    parser.add_argument(
        "--skip-cache-hash-verification", dest="verify_cache_hashes",
        action="store_false", help="Diagnostic only; formal runs verify inputs",
    )
    return parser.parse_args()


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _require_available_memory(minimum_gib: float) -> None:
    path = Path("/proc/meminfo")
    if minimum_gib <= 0 or not path.is_file():
        return
    values = {}
    for line in path.read_text(encoding="ascii").splitlines():
        key, value = line.split(":", 1)
        values[key] = int(value.strip().split()[0])
    available_gib = values["MemAvailable"] / 1024.0 ** 2
    if available_gib < minimum_gib:
        raise RuntimeError(
            f"Need {minimum_gib:.1f} GiB host memory; {available_gib:.1f} GiB available"
        )


def _loader(task: str):
    cfg = TASK_REGISTRY[task]
    module = __import__(cfg["loader_module"], fromlist=[cfg["loader_class"]])
    return getattr(module, cfg["loader_class"])()


def _validate_subject(task: str, loader, subject: str) -> None:
    if task == "mi_bci":
        subjects = sorted(
            path.name for path in loader.data_dir.iterdir()
            if path.is_dir() and path.name.startswith("A")
        )
    else:
        subjects = loader.list_subjects()
    if subject not in subjects:
        raise ValueError(f"Unknown {task} subject: {subject}")


def _openbmi_block(loader, subject: str, session: int, block: str):
    path = loader._file_path(subject, session)
    payload = loadmat(
        str(path), variable_names=[block], squeeze_me=True,
        struct_as_record=False,
    )
    if block not in payload:
        raise ValueError(f"{block} is absent from {path}")
    data = payload[block]
    epochs = np.asarray(data.smt)
    labels = np.asarray(data.y_dec).reshape(-1)
    if epochs.ndim != 3 or epochs.shape[0] != 4000 or epochs.shape[2] != 62:
        raise ValueError(f"Unexpected {block}.smt shape in {path}: {epochs.shape}")
    if epochs.shape[1] != len(labels):
        raise ValueError(f"Trial/label mismatch in {path}:{block}")
    if not set(np.unique(labels).tolist()).issubset({1, 2}):
        raise ValueError(f"Unexpected labels in {path}:{block}")
    trials = np.transpose(epochs, (1, 2, 0)).astype(np.float64, copy=False)
    resampled = resample_poly(trials, up=32, down=125, axis=-1).astype(np.float32)
    del trials, epochs, payload
    return resampled, labels.astype(np.int64, copy=False) - 1


def _load_sessions(task: str, loader, subject: str):
    sources = []
    if task == "mi_bci":
        sessions = []
        for role, loader_session, source_name in (
            ("session1", "train", "training.mat"),
            ("session2", "eval", "evaluation.mat"),
        ):
            X, y = loader.load_subject_256hz_trials(subject, session=loader_session)
            source = loader.data_dir / subject / source_name
            sources.append({
                "role": role, "block": source_name, "path": str(source),
                "sha256": sha256_file(source), "n_trials": int(len(y)),
            })
            sessions.append((X, y))
        return sessions[0], sessions[1], sources

    sessions = []
    for session in (1, 2):
        arrays, labels = [], []
        source = loader._file_path(subject, session)
        source_sha256 = sha256_file(source)
        for block in OPENBMI_BLOCKS:
            X, y = _openbmi_block(loader, subject, session, block)
            arrays.append(X)
            labels.append(y)
            sources.append({
                "role": f"session{session}", "block": block,
                "path": str(source), "sha256": source_sha256,
                "n_trials": int(len(y)),
            })
        sessions.append((np.concatenate(arrays), np.concatenate(labels)))
    return sessions[0], sessions[1], sources


def _cache_identity(task: str, subject: str) -> Dict[str, Any]:
    data_scope = (
        "training_and_evaluation_sessions"
        if task == "mi_bci"
        else "both_labeled_EEG_MI_train_and_EEG_MI_test_blocks_per_session"
    )
    return {
        "pipeline_revision": PIPELINE_REVISION,
        "task": task,
        "subject": subject,
        "data_scope": data_scope,
        "target_sfreq_hz": TARGET_SFREQ,
        "bandpass_hz": [1.0, 45.0],
        "bandpass_order": 3,
    }


def _verify_cache(subject_dir: Path, expected_identity: Dict[str, Any], verify: bool):
    manifest = _read_json(subject_dir / "manifest.json")
    if manifest.get("status") != "complete" or manifest.get("identity") != expected_identity:
        raise ValueError(f"Cross-session cache identity mismatch: {subject_dir}")
    arrays = {
        name: load_array(subject_dir, record, verify_hash=verify)
        for name, record in manifest["arrays"].items()
    }
    if manifest.get("joint_contract_sha256") != joint_record_hash(
        manifest["arrays"],
        ("session1_clean", "session1_labels", "session1_uid",
         "session2_clean", "session2_labels", "session2_uid"),
    ):
        raise ValueError(f"Cross-session joint contract mismatch: {subject_dir}")
    return arrays, manifest


def _prepare_cache(task: str, subject: str, cache_root: Path, verify: bool, loader=None):
    identity = _cache_identity(task, subject)
    subject_dir = cache_root / task / subject
    manifest_path = subject_dir / "manifest.json"
    if manifest_path.is_file():
        return _verify_cache(subject_dir, identity, verify)
    subject_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(subject_dir / ".build.lock", wait=True):
        if manifest_path.is_file():
            return _verify_cache(subject_dir, identity, verify)
        loader = loader if loader is not None else _loader(task)
        _validate_subject(task, loader, subject)
        (X1, y1), (X2, y2), sources = _load_sessions(task, loader, subject)
        bandpass = _design_bandpass(1.0, 45.0, TARGET_SFREQ, order=3)
        clean1 = _apply_filter(X1, bandpass).astype(np.float32, copy=False)
        clean2 = _apply_filter(X2, bandpass).astype(np.float32, copy=False)
        uid1 = np.asarray(
            [f"{task}:{subject}:session1:trial{i:04d}" for i in range(len(y1))],
            dtype="<U96",
        )
        uid2 = np.asarray(
            [f"{task}:{subject}:session2:trial{i:04d}" for i in range(len(y2))],
            dtype="<U96",
        )
        values = {
            "session1_clean": clean1,
            "session1_labels": y1.astype(np.int64, copy=False),
            "session1_uid": uid1,
            "session2_clean": clean2,
            "session2_labels": y2.astype(np.int64, copy=False),
            "session2_uid": uid2,
        }
        records = {
            name: atomic_save_array(value, subject_dir / f"{name}.npy")
            for name, value in values.items()
        }
        ordered = tuple(values)
        manifest = {
            "status": "complete",
            "identity": identity,
            "sources": sources,
            "arrays": records,
            "joint_contract_sha256": joint_record_hash(records, ordered),
            "created_at": datetime.now().isoformat(),
        }
        atomic_json_dump(manifest, manifest_path)
    return _verify_cache(subject_dir, identity, verify)


def _stratified_session_split(
    labels: np.ndarray, validation_fraction: float, split_seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("--validation-fraction must be in (0, 0.5)")
    indices = np.arange(len(labels), dtype=np.int64)
    fit, validation = train_test_split(
        indices, test_size=validation_fraction, random_state=split_seed,
        shuffle=True, stratify=labels,
    )
    fit = np.sort(fit.astype(np.int64, copy=False))
    validation = np.sort(validation.astype(np.int64, copy=False))
    if np.intersect1d(fit, validation).size or len(fit) + len(validation) != len(labels):
        raise AssertionError("Session-1 fit/validation split is not disjoint and exhaustive")
    return fit, validation


def _code_identity(classifier_name: str) -> Dict[str, str]:
    paths = [
        Path(__file__).resolve(),
        PROJECT_ROOT / "protocols" / "experiment_v3.py",
        PROJECT_ROOT / "classifiers" / "models.py",
        PROJECT_ROOT / "evaluation" / "metrics.py",
    ]
    external = {
        "EEGNetRef": "eegnet_ref.py",
        "DeepConvNet": "deepconvnet.py",
        "FBCNet": "fbcnet.py",
    }
    paths.append(PROJECT_ROOT / "classifiers" / "external" / external[classifier_name])
    return {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in paths}


def _classifier_base_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    batch_sizes = {
        "EEGNetRef": args.eegnet_batch_size,
        "DeepConvNet": args.deepconvnet_batch_size,
        "FBCNet": args.fbcnet_batch_size,
    }
    kwargs: Dict[str, Any] = {
        "epochs": args.epochs,
        "patience": args.patience,
        "lr": 1e-3,
        "batch_size": batch_sizes[args.classifier],
    }
    if args.classifier == "EEGNetRef":
        kwargs["C1"] = 128
    if args.classifier == "FBCNet":
        kwargs["sfreq"] = TARGET_SFREQ
    return kwargs


def _run(args: argparse.Namespace) -> None:
    _require_available_memory(args.min_available_memory_gib)
    arrays, cache_manifest = _prepare_cache(
        args.task, args.subject, args.cache_dir, args.verify_cache_hashes,
    )
    X1 = np.asarray(arrays["session1_clean"])
    y1 = np.asarray(arrays["session1_labels"])
    uid1 = np.asarray(arrays["session1_uid"])
    # Batched torch conversion warns on read-only memmaps even though inference
    # does not mutate them.  One subject fits comfortably in host memory, so
    # make an explicit writable copy for a clean and well-defined boundary.
    X2 = np.array(arrays["session2_clean"], dtype=np.float32, copy=True)
    y2 = np.asarray(arrays["session2_labels"])
    uid2 = np.asarray(arrays["session2_uid"])
    if set(uid1.tolist()) & set(uid2.tolist()):
        raise AssertionError("Session leakage detected in trial UIDs")
    fit_idx, validation_idx = _stratified_session_split(
        y1, args.validation_fraction, args.split_seed,
    )
    base_kwargs = _classifier_base_kwargs(args)
    device = f"cuda:{args.gpu}"
    kwargs = _classifier_kwargs(base_kwargs, X1, y1, device)
    dependency = {
        "pipeline_revision": PIPELINE_REVISION,
        "cache_joint_contract_sha256": cache_manifest["joint_contract_sha256"],
        "task": args.task,
        "subject": args.subject,
        "classifier": args.classifier,
        "implementation_variant": IMPLEMENTATION_VARIANTS[args.classifier],
        "model_seed": args.model_seed,
        "split_seed": args.split_seed,
        "validation_fraction": args.validation_fraction,
        "fit_indices_sha256": sha256_array(fit_idx),
        "validation_indices_sha256": sha256_array(validation_idx),
        "classifier_kwargs": {key: value for key, value in kwargs.items() if key != "device"},
        "code_sha256": _code_identity(args.classifier),
    }
    dependency_sha256 = sha256_json(dependency)
    result_dir = (
        args.save_dir / args.task / args.subject / args.classifier
        / f"seed_{args.model_seed}"
    )
    manifest_path = result_dir / "manifest.json"
    result_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(result_dir / ".run.lock", wait=False):
        if manifest_path.is_file():
            existing = _read_json(manifest_path)
            if (
                existing.get("status") == "complete"
                and existing.get("dependency_sha256") == dependency_sha256
            ):
                print(f"skip_complete {manifest_path}", flush=True)
                return
            raise ValueError(f"Existing result has a different dependency: {manifest_path}")
        classifier = _train_one(
            args.classifier, kwargs, X1[fit_idx], y1[fit_idx],
            X1[validation_idx], y1[validation_idx], args.model_seed,
        )
        y_pred, y_proba = _predict_once(
            args.classifier, classifier, X2, device,
            batch_size=args.eval_batch_size,
        )
        if getattr(classifier, "_model", None) is not None:
            classifier._model.to("cpu")
            classifier.device = "cpu"
            torch.cuda.empty_cache()
        metrics = compute_task_metrics(y2, y_pred, y_proba)
        records = {
            "test_uid": atomic_save_array(uid2, result_dir / "test_uid.npy"),
            "y_true": atomic_save_array(y2, result_dir / "y_true.npy"),
            "y_pred": atomic_save_array(y_pred, result_dir / "y_pred.npy"),
            "y_proba": atomic_save_array(y_proba, result_dir / "y_proba.npy"),
            "fit_indices": atomic_save_array(fit_idx, result_dir / "fit_indices.npy"),
            "validation_indices": atomic_save_array(
                validation_idx, result_dir / "validation_indices.npy"
            ),
        }
        checkpoint = _atomic_pickle_dump(classifier, result_dir / "classifier.pkl")
        manifest = {
            "status": "complete",
            "dependency": dependency,
            "dependency_sha256": dependency_sha256,
            "metrics": metrics,
            "n_fit": int(len(fit_idx)),
            "n_validation": int(len(validation_idx)),
            "n_test": int(len(y2)),
            "best_epoch": getattr(classifier, "best_epoch_", None),
            "best_validation_score": getattr(classifier, "best_val_score_", None),
            "arrays": records,
            "checkpoint": checkpoint,
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            },
            "completed_at": datetime.now().isoformat(),
        }
        atomic_json_dump(manifest, manifest_path)
        print(
            f"complete task={args.task} subject={args.subject} "
            f"classifier={args.classifier} seed={args.model_seed} "
            f"balanced_accuracy={metrics['balanced_accuracy']:.6f}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    for name in (
        "epochs", "patience", "eegnet_batch_size", "deepconvnet_batch_size",
        "fbcnet_batch_size", "eval_batch_size",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    _run(args)


if __name__ == "__main__":
    main()
