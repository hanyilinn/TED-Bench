"""Leakage-safe fixed-classifier benchmark protocol.

The classifier is trained once per subject-independent fold on clean EEG.  All
noise levels for a given artifact type share the same sampled artifact and
spatial mixing; only the scale changes. Denoisers consume overlapping 512-point
windows and downstream classifiers receive their overlap-add reconstruction.
"""
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

from classifiers.models import get_classifier
from evaluation.metrics import (
    compute_all_signal_metrics,
    compute_task_metrics,
    compute_utility_metrics,
)
from utils.denoising_windows import denoise_overlap_add


def _stable_seed(base_seed: int, *parts: object) -> int:
    payload = "|".join([str(base_seed), *map(str, parts)]).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _atomic_json_dump(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    with open(temporary, "w") as handle:
        json.dump(payload, handle, indent=2, default=str, allow_nan=False)
    os.replace(temporary, path)


def _stratified_cap(
    X: np.ndarray,
    y: np.ndarray,
    max_windows: Optional[int],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically cap a dataset without dropping a class."""
    if max_windows is None or len(y) <= max_windows:
        return X, y
    classes, counts = np.unique(y, return_counts=True)
    rng = np.random.RandomState(seed)
    allocations = np.maximum(
        1, np.floor(max_windows * counts / counts.sum()).astype(int)
    )
    while allocations.sum() > max_windows:
        eligible = np.flatnonzero(allocations > 1)
        allocations[eligible[np.argmax(allocations[eligible])]] -= 1
    while allocations.sum() < max_windows:
        eligible = np.flatnonzero(allocations < counts)
        allocations[eligible[np.argmax(counts[eligible] - allocations[eligible])]] += 1
    selected = []
    for label, allocation in zip(classes, allocations):
        candidates = np.flatnonzero(y == label)
        selected.extend(rng.choice(candidates, allocation, replace=False))
    selected = np.sort(np.asarray(selected, dtype=np.int64))
    return X[selected], y[selected]


def _bandpass_all(injector, X: np.ndarray) -> np.ndarray:
    # One vectorized filter pass over the whole [n_trials, n_ch, n_time] array:
    # sosfiltfilt filters every trial/channel independently along the last
    # axis, so this is bit-identical to the per-trial loop but avoids
    # n_trials Python-level calls (important for 20k-window folds).
    return injector._preprocess_eeg(X).astype(np.float32)


def _denoise_with_chunking(
    noisy: np.ndarray,
    model_name: str,
    noise_type: str,
    task_name: str,
    use_finetuned: bool,
    device: str,
    chunk_size: int = 512,
    trial_batch_size: int = 32,
) -> np.ndarray:
    """Compatibility wrapper for boundary-safe 512-point overlap-add."""
    return denoise_overlap_add(
        noisy, model_name, noise_type, task_name, use_finetuned, device,
        window_size=chunk_size, hop_size=chunk_size // 2,
        trial_batch_size=trial_batch_size,
    )


def _safe_fit(clf, X: np.ndarray, y: np.ndarray) -> None:
    try:
        clf.fit(X, y, verbose=False)
    except TypeError:
        clf.fit(X, y)


def _predict_batched(clf, X: np.ndarray, batch_size: int = 32):
    predictions, probabilities = [], []
    proba_available = True
    for start in range(0, len(X), batch_size):
        batch = X[start:start + batch_size]
        predictions.append(clf.predict(batch))
        if proba_available:
            try:
                probabilities.append(clf.predict_proba(batch))
            except (AttributeError, NotImplementedError):
                proba_available = False
                probabilities = []
    y_pred = np.concatenate(predictions)
    y_proba = np.concatenate(probabilities) if proba_available else None
    return y_pred, y_proba


def _unpack_split(split: tuple, fallback_name: str):
    """Normalize the six-field loaders and CHB-MIT's eight-field loader."""
    if len(split) == 6:
        train_subjects, test_subjects, X_train, y_train, X_test, y_test = split
        return fallback_name, train_subjects, test_subjects, X_train, y_train, X_test, y_test, {}
    if len(split) == 8:
        fold_idx, train_subjects, test_subjects, X_train, y_train, X_test, y_test, metadata = split
        return f"fold_{fold_idx}", train_subjects, test_subjects, X_train, y_train, X_test, y_test, metadata
    raise ValueError(f"Unsupported split contract with {len(split)} fields")


def _small_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: value
        for key, value in metadata.items()
        if not isinstance(value, np.ndarray)
    }


def _classifier_qc(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    predicted_classes = np.unique(y_pred)
    return {
        "predicted_classes": predicted_classes.astype(int).tolist(),
        "ground_truth_classes": np.unique(y_true).astype(int).tolist(),
        "informative": bool(len(predicted_classes) >= 2),
    }


def run_protocol_a_v2(
    task_loader,
    noise_injector,
    denoiser_names: List[str],
    noise_types: List[str],
    snr_levels: List[float],
    classifier_name: str,
    classifier_kwargs: dict,
    task_name: str,
    cv: str = "loso",
    use_finetuned: bool = False,
    device: str = "cuda:0",
    save_dir: Optional[Path] = None,
    split_method: Optional[str] = None,
    sfreq: float = 256.0,
    seed: int = 42,
    max_folds: Optional[int] = None,
    max_train_windows: int = 20000,
    max_test_windows: int = 5000,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Protocol A and persist an auditable, incrementally updated result."""
    if use_finetuned:
        raise ValueError(
            "Fine-tuned checkpoints are disabled: task-global fine-tuning leaks "
            "test subjects. Fold-specific checkpoints are required."
        )

    method_name = split_method or (
        "loso_splits" if cv == "loso" else "subject_kfold_splits"
    )
    split_factory = getattr(task_loader, method_name)
    split_iter: Iterable[tuple]
    if cv == "kfold" and method_name == "subject_kfold_splits":
        split_iter = split_factory(n_folds=5)
        expected_folds = 5
    else:
        split_iter = split_factory()
        expected_folds = len(task_loader.list_subjects())
    if max_folds is not None:
        expected_folds = min(expected_folds, max_folds)

    run_id = run_id or f"{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    suffix = "_finetuned" if use_finetuned else ""
    result_path = (
        Path(save_dir) / f"protocol_A_{classifier_name}{suffix}.json"
        if save_dir else None
    )
    new_results: Dict[str, Any] = {
        "schema_version": 2,
        "pipeline_revision": "2.1_artifact_spatial_crossfade_ola",
        "run_id": run_id,
        "status": "running",
        "protocol": "A_v2_fixed_classifier",
        "task": task_name,
        "classifier": classifier_name,
        "denoisers": denoiser_names,
        "noise_types": noise_types,
        "snr_levels": [float(value) for value in snr_levels],
        "sampling_rate_hz": float(sfreq),
        "split_method": method_name,
        "seed": int(seed),
        "artifact_manifest": noise_injector.partition_manifest,
        "started_at": datetime.now().isoformat(),
        "expected_folds": expected_folds,
        "completed_folds": 0,
        "failures": [],
        "quality_warnings": [],
        "folds": {},
    }
    if result_path and result_path.exists():
        with open(result_path) as handle:
            results = json.load(handle)
        identity_fields = (
            "task", "classifier", "denoisers", "noise_types", "snr_levels",
            "split_method", "seed", "expected_folds", "pipeline_revision",
        )
        mismatched = [
            field for field in identity_fields
            if results.get(field) != new_results.get(field)
        ]
        if mismatched:
            raise ValueError(
                f"Cannot resume {result_path}; configuration changed: "
                f"{mismatched}"
            )
        results["status"] = "running"
        results.setdefault("resume_events", []).append(
            {"resumed_at": datetime.now().isoformat(), "pid": os.getpid()}
        )
        print(
            f"Resuming {result_path}: {len(results.get('folds', {}))}/"
            f"{expected_folds} folds already complete"
        )
    else:
        results = new_results
    if result_path:
        _atomic_json_dump(results, result_path)

    for fold_index, raw_split in enumerate(split_iter):
        if max_folds is not None and fold_index >= max_folds:
            break
        (
            fold_name,
            train_subjects,
            test_subjects,
            X_train,
            y_train,
            X_test,
            y_test,
            split_metadata,
        ) = _unpack_split(raw_split, f"fold_{fold_index}")
        if fold_name in results["folds"]:
            print(f"Skipping completed {fold_name}")
            continue
        print(f"\n{'=' * 50}\n Fold {fold_name} ({fold_index + 1}/{expected_folds})")
        print(f"  Train: {len(y_train)} windows, Test: {len(y_test)} windows")

        fold_seed = _stable_seed(seed, task_name, fold_name)
        X_train, y_train = _stratified_cap(
            X_train, y_train, max_train_windows, fold_seed
        )
        X_test, y_test = _stratified_cap(
            X_test, y_test, max_test_windows, fold_seed + 1
        )
        X_train_bp = _bandpass_all(noise_injector, X_train)
        X_test_bp = _bandpass_all(noise_injector, X_test)

        kwargs = {
            "n_channels": X_train_bp.shape[1],
            "n_timepoints": X_train_bp.shape[2],
            "n_classes": classifier_kwargs.get(
                "n_classes", len(np.unique(y_train))
            ),
            **classifier_kwargs,
            "device": device,
        }
        print(f"  Training {classifier_name} on {device}...")
        started = time.time()
        clf = get_classifier(classifier_name, **kwargs)
        _safe_fit(clf, X_train_bp, y_train)
        print(f"  Training done in {time.time() - started:.1f}s")

        y_pred_clean, y_proba_clean = _predict_batched(clf, X_test_bp)
        clean_metrics = compute_task_metrics(
            y_test, y_pred_clean, y_proba_clean
        )
        qc = _classifier_qc(y_test, y_pred_clean)
        if not qc["informative"]:
            warning = {
                "fold": fold_name,
                "type": "collapsed_clean_classifier",
                **qc,
            }
            results["quality_warnings"].append(warning)
            print(f"  WARNING: clean classifier collapsed to {qc['predicted_classes']}")

        fold_results: Dict[str, Any] = {
            "train_subjects": list(map(str, train_subjects)),
            "test_subjects": (
                list(map(str, test_subjects))
                if isinstance(test_subjects, (list, tuple, np.ndarray))
                else [str(test_subjects)]
            ),
            "n_train_windows": int(len(y_train)),
            "n_test_windows": int(len(y_test)),
            "class_counts_train": {
                str(label): int(count)
                for label, count in zip(*np.unique(y_train, return_counts=True))
            },
            "class_counts_test": {
                str(label): int(count)
                for label, count in zip(*np.unique(y_test, return_counts=True))
            },
            "split_metadata": _small_metadata(split_metadata),
            "classifier_qc": qc,
            "clean": {"task_metrics": clean_metrics},
            "conditions": {},
        }

        for noise_type in noise_types:
            condition_seed = _stable_seed(
                seed, task_name, fold_name, noise_type
            )
            injected = noise_injector.inject_dB(
                X_test,
                noise_type,
                snr_db=[0.0],
                seed=condition_seed,
            )
            clean_aligned = injected["clean"]
            unit_noise = injected["noise"]
            for snr_db in snr_levels:
                # The 0 dB corruption has unit linear SNR.  Re-scaling that
                # exact realization varies only SNR, without allocating an
                # n_snr-fold tensor (critical for 30-second sleep windows).
                noise_scale = 10 ** (-0.05 * float(snr_db))
                noisy = clean_aligned + noise_scale * unit_noise
                y_pred_noisy, y_proba_noisy = _predict_batched(clf, noisy)
                noisy_metrics = compute_task_metrics(
                    y_test, y_pred_noisy, y_proba_noisy
                )
                condition_key = f"{noise_type}_{snr_db:.1f}dB"
                condition: Dict[str, Any] = {
                    "snr_db": float(snr_db),
                    "noise_type": noise_type,
                    "corruption_seed": int(condition_seed),
                    "noisy": {"task_metrics": noisy_metrics},
                    "denoisers": {},
                }
                for model_name in denoiser_names:
                    try:
                        denoised = _denoise_with_chunking(
                            noisy,
                            model_name,
                            noise_type,
                            task_name,
                            use_finetuned,
                            device,
                        )
                        y_pred, y_proba = _predict_batched(clf, denoised)
                        task_metrics = compute_task_metrics(
                            y_test, y_pred, y_proba
                        )
                        condition["denoisers"][model_name] = {
                            "status": "complete",
                            "task_metrics": task_metrics,
                            "signal_metrics": compute_all_signal_metrics(
                                noisy, denoised, clean_aligned, sfreq=sfreq
                            ),
                            "utility_metrics": compute_utility_metrics(
                                clean_metrics, noisy_metrics, task_metrics
                            ),
                        }
                        print(
                            f"    [{condition_key}] {model_name}: "
                            f"Acc={task_metrics['accuracy']:.4f}"
                        )
                    except Exception as error:
                        failure = {
                            "fold": fold_name,
                            "condition": condition_key,
                            "denoiser": model_name,
                            "error": f"{type(error).__name__}: {error}",
                        }
                        results["failures"].append(failure)
                        condition["denoisers"][model_name] = {
                            "status": "failed",
                            "error": failure["error"],
                            "traceback": traceback.format_exc(),
                        }
                        print(
                            f"    [{condition_key}] {model_name}: "
                            f"FAILED - {failure['error']}"
                        )
                    finally:
                        # Keeping all six denoisers resident alongside a long-
                        # window classifier can exhaust a 10 GB GPU. Reloading
                        # checkpoints is cheap relative to inference and keeps
                        # each condition's peak memory bounded.
                        from denoisers.inference import clear_cache
                        clear_cache()
                fold_results["conditions"][condition_key] = condition

        results["folds"][fold_name] = fold_results
        results["completed_folds"] = len(results["folds"])
        if result_path:
            _atomic_json_dump(results, result_path)

    complete = results["completed_folds"] == results["expected_folds"]
    results["status"] = (
        "complete" if complete and not results["failures"]
        else "complete_with_warnings" if complete
        else "incomplete"
    )
    results["finished_at"] = datetime.now().isoformat()
    if result_path:
        _atomic_json_dump(results, result_path)
    return results
