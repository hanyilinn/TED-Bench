#!/usr/bin/env python3
"""Motor-imagery v2 artifact-removal benchmark shard.

The shard trains/evaluates one dataset split under the accepted MI v2 decoder
settings and writes a single resumable manifest. It intentionally does not
reuse legacy v4 result files, because those used a different classifier budget.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import pickle
import platform
import random
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Tuple

import numpy as np
import scipy
import sklearn
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from classifiers.external.eegnet_ref import EEGNetRefClassifier
from classifiers.external.ifnet import IFNetClassifier
from evaluation.metrics import compute_all_signal_metrics, compute_task_metrics
from protocols.experiment_v2 import _stable_seed
from run_clean_cross_session import _stratified_session_split
from run_decoder_v2 import _Window
from utils.denoising_windows import OLA_METADATA, denoise_overlap_add
from utils.noise_injector_v2 import NoiseInjectorV2
from utils.prepared_cache_v4 import (
    atomic_json_dump,
    atomic_save_array,
    load_array,
    sha256_array,
    sha256_file,
    sha256_json,
)

PIPELINE_REVISION = "mi_v2_artifact_eval_v1"
CLASSIFIERS = ("EEGNetRef", "IFNet")
# Canonical denoiser set for the v1 benchmark. The first 2-denoiser sweep ran
# EEGIFNet + EEGDnet; SimpleCNN/ResCNN/CT_DCENet were added later (results in a
# separate save-dir so identity_sha256 differs per denoiser list). New denoisers
# must exist in denoisers/inference._MODEL_META (or the EEGIFNet pair special-case).
DENOISERS = ("EEGIFNet", "EEGDnet", "SimpleCNN", "ResCNN", "CT_DCENet")
PROTOCOLS = ("frozen_clean", "noise_augmented", "denoiser_aware")
NOISE_TYPES = ("EOG", "EMG", "ECG", "motion")
SNR_LEVELS = (-5.0, 0.0, 5.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paradigm", choices=("zero_cal", "cross_session"), required=True)
    parser.add_argument("--task", choices=("mi_bci", "openbmi_mi"), required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--subject")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--classifiers", nargs="+", default=list(CLASSIFIERS))
    parser.add_argument("--denoisers", nargs="+", default=list(DENOISERS))
    parser.add_argument("--noise-types", nargs="+", default=list(NOISE_TYPES))
    parser.add_argument("--snr-levels", nargs="+", type=float, default=list(SNR_LEVELS))
    parser.add_argument("--save-dir", type=Path, default=Path("results_mi_v2_artifact_eval"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--window-start", type=float, default=0.5)
    parser.add_argument("--window-end", type=float, default=3.5)
    parser.add_argument("--denoise-batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--epochs-override", type=int)
    parser.add_argument("--max-fit-trials", type=int)
    parser.add_argument("--max-test-trials", type=int)
    parser.set_defaults(verify_cache_hashes=True)
    parser.add_argument("--skip-cache-hash-verification", dest="verify_cache_hashes", action="store_false")
    return parser.parse_args()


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


def _reset_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _atomic_pickle_dump(value: Any, path: Path) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.partial-", suffix=".pkl"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": path.name,
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }


def _load_pickle(root: Path, record: Mapping[str, Any]):
    path = root / str(record["path"])
    if int(path.stat().st_size) != int(record["size_bytes"]):
        raise ValueError(f"Classifier checkpoint size mismatch: {path}")
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Classifier checkpoint hash mismatch: {path}")
    with open(path, "rb") as handle:
        return pickle.load(handle)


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


def _stratified_cap(X: np.ndarray, y: np.ndarray, maximum: int | None, seed: int):
    if maximum is None or len(y) <= maximum:
        return X, y
    rng = np.random.RandomState(seed)
    selected = []
    labels, counts = np.unique(y, return_counts=True)
    alloc = np.maximum(1, np.floor(maximum * counts / counts.sum()).astype(int))
    while alloc.sum() > maximum:
        idx = np.flatnonzero(alloc > 1)
        alloc[idx[np.argmax(alloc[idx])]] -= 1
    while alloc.sum() < maximum:
        idx = np.flatnonzero(alloc < counts)
        alloc[idx[np.argmax(counts[idx] - alloc[idx])]] += 1
    for label, n_take in zip(labels, alloc):
        candidates = np.flatnonzero(y == label)
        selected.extend(rng.choice(candidates, int(n_take), replace=False))
    selected = np.sort(np.asarray(selected, dtype=np.int64))
    return X[selected], y[selected]


def _split_id(args: argparse.Namespace) -> str:
    return f"fold_{args.fold}" if args.paradigm == "zero_cal" else str(args.subject)


def _default_cache(args: argparse.Namespace) -> Path:
    if args.paradigm == "zero_cal":
        if args.task == "mi_bci":
            return Path("prepared_cache_v4/mi_bci/formal_m5_0db_cache_v1")
        return Path("prepared_cache_v4/openbmi_mi/sm20_m5_0db_cache_v1")
    if args.task == "mi_bci":
        return Path("prepared_cache_clean_cross_session_v1/mi_bci")
    return Path("prepared_cache_clean_cross_session_sm20/openbmi_mi")


def _load_split(args: argparse.Namespace) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    cache_root = args.cache_dir or _default_cache(args)
    if args.paradigm == "zero_cal":
        if args.fold is None:
            raise ValueError("--fold is required for zero_cal")
        fold_dir = cache_root / "folds" / f"fold_{args.fold}"
        manifest = _read_json(fold_dir / "manifest.json")
        if manifest.get("status") != "data_complete":
            raise RuntimeError(f"Prepared fold data are incomplete: {fold_dir}")
        arrays = manifest["arrays"]
        get = lambda name: np.asarray(
            load_array(fold_dir, arrays[name], verify_hash=args.verify_cache_hashes)
        )
        data = {
            "X_fit": get("fit_clean"),
            "y_fit": get("fit_labels"),
            "X_val": get("validation_clean"),
            "y_val": get("validation_labels"),
            "X_test": get("test_clean"),
            "y_test": get("test_labels"),
        }
        split_meta = {
            "cache_root": str(cache_root),
            "fold_content_sha256": manifest.get("fold_content_sha256"),
            "source_fold_content_sha256": manifest.get("source_fold_content_sha256"),
            "montage_revision": manifest.get("montage_revision"),
            "channels": manifest.get("channels"),
            "fold_seed": int(manifest["plan"]["fold_seed"]),
        }
    else:
        if args.subject is None:
            raise ValueError("--subject is required for cross_session")
        subject_dir = cache_root / str(args.subject)
        manifest = _read_json(subject_dir / "manifest.json")
        if manifest.get("status") != "complete":
            raise RuntimeError(f"Prepared subject data are incomplete: {subject_dir}")
        arrays = manifest["arrays"]
        get = lambda name: np.asarray(
            load_array(subject_dir, arrays[name], verify_hash=args.verify_cache_hashes)
        )
        X1, y1 = get("session1_clean"), get("session1_labels")
        X2, y2 = get("session2_clean"), get("session2_labels")
        fit_idx, val_idx = _stratified_session_split(y1, 0.2, args.split_seed)
        data = {
            "X_fit": X1[fit_idx],
            "y_fit": y1[fit_idx],
            "X_val": X1[val_idx],
            "y_val": y1[val_idx],
            "X_test": X2,
            "y_test": y2,
        }
        split_meta = {
            "cache_root": str(cache_root),
            "cache_identity": manifest.get("identity"),
            "joint_contract_sha256": manifest.get("joint_contract_sha256"),
            "montage_revision": manifest.get("montage_revision"),
            "channels": manifest.get("channels"),
            "model_seed": args.model_seed,
            "split_seed": args.split_seed,
            "fit_indices_sha256": sha256_array(fit_idx),
            "validation_indices_sha256": sha256_array(val_idx),
            "fold_seed": _stable_seed(args.model_seed, args.task, args.subject),
        }
    data["X_fit"], data["y_fit"] = _stratified_cap(
        data["X_fit"], data["y_fit"], args.max_fit_trials, split_meta["fold_seed"]
    )
    data["X_test"], data["y_test"] = _stratified_cap(
        data["X_test"], data["y_test"], args.max_test_trials, split_meta["fold_seed"] + 1
    )
    return data, split_meta


def _window(window: _Window, X: np.ndarray) -> np.ndarray:
    return np.array(window(np.asarray(X, dtype=np.float32)), dtype=np.float32, copy=True)


def _classifier_kwargs(
    args: argparse.Namespace,
    classifier_name: str,
    protocol: str,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    device: str,
) -> Tuple[Dict[str, Any], bool]:
    epochs = args.epochs_override
    use_full_window_fit = False
    if classifier_name == "IFNet":
        if epochs is None:
            epochs = 1000 if args.paradigm == "cross_session" else 600
        rta_m = 5 if args.paradigm == "cross_session" else 0
        use_full_window_fit = rta_m > 0
        return {
            "n_channels": X_train.shape[1],
            "n_timepoints": 768,
            "n_classes": len(np.unique(y_train)),
            "device": device,
            "lr": 2.0 ** -12,
            "weight_decay": 0.01,
            "batch_size": 32,
            "epochs": int(epochs),
            "patience": int(epochs),
            "rta_m": rta_m,
            "rta_crop_points": 768,
        }, use_full_window_fit
    if epochs is None:
        epochs = 600 if args.paradigm == "cross_session" else 500
    return {
        "n_channels": X_train.shape[1],
        "n_timepoints": 768,
        "n_classes": len(np.unique(y_train)),
        "device": device,
        "lr": 1e-3,
        "C1": 128,
        "batch_size": 64 if args.paradigm == "cross_session" else 128,
        "epochs": int(epochs),
        "patience": 50 if args.epochs_override is None else int(epochs),
    }, use_full_window_fit


def _fit_classifier(clf, X, y, X_val, y_val) -> None:
    signature = inspect.signature(clf.fit)
    has_var_kwargs = any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    )
    supports_validation = (
        has_var_kwargs
        or ("X_val" in signature.parameters and "y_val" in signature.parameters)
    )
    supports_verbose = has_var_kwargs or "verbose" in signature.parameters
    if supports_validation:
        kwargs = {"X_val": X_val, "y_val": y_val}
        if supports_verbose:
            kwargs["verbose"] = False
        clf.fit(X, y, **kwargs)
    elif supports_verbose:
        clf.fit(X, y, verbose=False)
    else:
        clf.fit(X, y)


def _train_classifier(
    args: argparse.Namespace,
    classifier_name: str,
    protocol: str,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: str,
    window: _Window,
    seed: int,
) -> Tuple[Any, Dict[str, Any]]:
    kwargs, use_full = _classifier_kwargs(
        args, classifier_name, protocol, model_name, X_train, y_train, device
    )
    _reset_seed(seed)
    clf = IFNetClassifier(**kwargs) if classifier_name == "IFNet" else EEGNetRefClassifier(**kwargs)
    started = time.time()
    fit_X = X_train if use_full else _window(window, X_train)
    val_X = _window(window, X_val)
    _fit_classifier(clf, fit_X, y_train, val_X, y_val)
    if getattr(clf, "_model", None) is not None:
        clf._model.to("cpu")
        clf.device = "cpu"
        torch.cuda.empty_cache()
    manifest = {
        "classifier": classifier_name,
        "protocol": protocol,
        "denoiser": model_name,
        "seed": int(seed),
        "kwargs": {k: v for k, v in kwargs.items() if k != "device"},
        "used_full_window_fit": bool(use_full),
        "training_seconds": time.time() - started,
        "best_epoch": getattr(clf, "best_epoch_", None),
        "best_validation_score": getattr(clf, "best_val_score_", None),
    }
    return clf, manifest


def _predict_metrics(classifier, X: np.ndarray, y: np.ndarray, device: str, window: _Window) -> Dict[str, Any]:
    model = getattr(classifier, "_model", None)
    if model is not None:
        model.to(device)
        classifier.device = device
    X_eval = _window(window, X)
    prediction = classifier.predict(X_eval)
    probability = classifier.predict_proba(X_eval)
    metrics = compute_task_metrics(y, prediction, probability)
    if model is not None:
        model.to("cpu")
        classifier.device = "cpu"
        torch.cuda.empty_cache()
    return metrics


def _clean_variant_mix(clean: np.ndarray, variant: np.ndarray, seed: int) -> np.ndarray:
    if clean.shape != variant.shape:
        raise ValueError("clean and variant arrays must align")
    rng = np.random.RandomState(seed)
    use_variant = np.zeros(len(clean), dtype=bool)
    use_variant[rng.permutation(len(clean))[: len(clean) // 2]] = True
    mixed = np.array(clean, dtype=np.float32, copy=True)
    mixed[use_variant] = variant[use_variant]
    return mixed


def _make_balanced_noisy_mix(
    clean: np.ndarray,
    noise_types: Iterable[str],
    snr_levels: Iterable[float],
    injector: NoiseInjectorV2,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    clean = np.asarray(clean, dtype=np.float32)
    noise_types = list(noise_types)
    snr_levels = np.asarray(list(snr_levels), dtype=np.float32)
    rng = np.random.RandomState(seed)
    assignment = np.tile(np.arange(len(noise_types)), int(np.ceil(len(clean) / len(noise_types))))
    rng.shuffle(assignment)
    assignment = assignment[: len(clean)]
    selected_snr = rng.choice(snr_levels, size=len(clean))
    noisy = np.empty_like(clean, dtype=np.float32)
    by_type = {}
    for type_index, noise_type in enumerate(noise_types):
        idx = np.flatnonzero(assignment == type_index)
        injected = injector.inject_dB(
            clean[idx], noise_type, snr_db=[0.0], seed=_stable_seed(seed, noise_type)
        )
        scale = 10.0 ** (-0.05 * selected_snr[idx])
        noisy[idx] = clean[idx] + injected["noise"] * scale[:, None, None]
        by_type[noise_type] = {
            "n_trials": int(len(idx)),
            "spatial_model": injected["spatial_model"],
            "spatial_mixing_sha256": injected["spatial_mixing_sha256"],
        }
    return noisy, {
        "sha256": sha256_array(noisy),
        "noise_types": noise_types,
        "snr_levels": [float(v) for v in snr_levels],
        "artifact_assignment": "balanced_then_shuffled",
        "snr_sampling": "uniform_over_configured_levels",
        "by_type": by_type,
    }


def _denoise_mix(
    noisy: np.ndarray,
    assignment_noise_types: Iterable[str],
    seed: int,
    denoiser: str,
    task_name: str,
    device: str,
    trial_batch_size: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    noise_types = list(assignment_noise_types)
    rng = np.random.RandomState(seed)
    assignment = np.tile(np.arange(len(noise_types)), int(np.ceil(len(noisy) / len(noise_types))))
    rng.shuffle(assignment)
    assignment = assignment[: len(noisy)]
    out = np.empty_like(noisy, dtype=np.float32)
    for type_index, noise_type in enumerate(noise_types):
        idx = np.flatnonzero(assignment == type_index)
        out[idx] = denoise_overlap_add(
            noisy[idx], denoiser, noise_type, task_name, False, device,
            trial_batch_size=trial_batch_size,
        )
        from denoisers.inference import clear_cache
        clear_cache()
    return out, {"sha256": sha256_array(out)}


def _result_dir(args: argparse.Namespace) -> Path:
    return args.save_dir / args.task / args.paradigm / _split_id(args)


def _code_identity() -> Dict[str, str]:
    paths = [
        PROJECT_ROOT / "run_mi_v2_artifact_eval.py",
        PROJECT_ROOT / "run_decoder_v2.py",
        PROJECT_ROOT / "classifiers" / "external" / "ifnet.py",
        PROJECT_ROOT / "classifiers" / "external" / "eegnet_ref.py",
        PROJECT_ROOT / "utils" / "noise_injector_v2.py",
        PROJECT_ROOT / "utils" / "denoising_windows.py",
        PROJECT_ROOT / "denoisers" / "inference.py",
        PROJECT_ROOT / "evaluation" / "metrics.py",
    ]
    return {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in paths}


def main() -> None:
    from mtb_eeg._runtime import file_lock as fcntl

    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    unknown_classifiers = sorted(set(args.classifiers) - set(CLASSIFIERS))
    unknown_denoisers = sorted(set(args.denoisers) - set(DENOISERS))
    if unknown_classifiers or unknown_denoisers:
        raise ValueError(f"Unsupported classifiers={unknown_classifiers}, denoisers={unknown_denoisers}")

    device = f"cuda:{args.gpu}"
    window = _Window(args.window_start, args.window_end)
    result_dir = _result_dir(args)
    result_dir.mkdir(parents=True, exist_ok=True)
    lock = _hold_process_lock(result_dir / ".run.lock")
    manifest_path = result_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        if manifest.get("status") == "complete":
            print(f"skip complete {manifest_path}", flush=True)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
            return

    data, split_meta = _load_split(args)
    channel_names = split_meta.get("channels")
    train_injector = NoiseInjectorV2(
        sfreq=256, seed=42, artifact_partition="train", channel_names=channel_names
    )
    test_injector = NoiseInjectorV2(
        sfreq=256, seed=43, artifact_partition="test", channel_names=channel_names
    )
    base_seed = int(split_meta["fold_seed"])
    identity = {
        "schema_version": 1,
        "pipeline_revision": PIPELINE_REVISION,
        "task": args.task,
        "paradigm": args.paradigm,
        "split": _split_id(args),
        "classifiers": list(args.classifiers),
        "denoisers": list(args.denoisers),
        "protocols": list(PROTOCOLS),
        "noise_types": list(args.noise_types),
        "snr_levels": [float(v) for v in args.snr_levels],
        "window": [args.window_start, args.window_end],
        "split_meta": split_meta,
        "code_sha256": _code_identity(),
        "runtime": _runtime(),
        "denoising_window": OLA_METADATA,
    }
    manifest = {
        **identity,
        "identity_sha256": sha256_json(identity),
        "status": "training",
        "started_at": datetime.now().isoformat(),
        "training": {},
        "clean": {},
        "conditions": {},
    }
    atomic_json_dump(manifest, manifest_path)

    X_fit = np.asarray(data["X_fit"], dtype=np.float32)
    y_fit = np.array(data["y_fit"], copy=True)
    X_val = np.asarray(data["X_val"], dtype=np.float32)
    y_val = np.array(data["y_val"], copy=True)
    X_test = np.asarray(data["X_test"], dtype=np.float32)
    y_test = np.array(data["y_test"], copy=True)

    train_noisy, train_aug_meta = _make_balanced_noisy_mix(
        X_fit, args.noise_types, args.snr_levels, train_injector,
        _stable_seed(base_seed, "train_aug"),
    )
    val_noisy, val_aug_meta = _make_balanced_noisy_mix(
        X_val, args.noise_types, args.snr_levels, train_injector,
        _stable_seed(base_seed, "val_aug"),
    )
    manifest["training_augmentation"] = {
        "fit": train_aug_meta,
        "validation": val_aug_meta,
    }
    atomic_json_dump(manifest, manifest_path)

    trained: Dict[str, Any] = {"frozen_clean": {}, "noise_augmented": {}, "denoiser_aware": {}}
    checkpoint_root = result_dir / "classifier_checkpoints"
    for classifier_name in args.classifiers:
        for protocol, fit_source, val_source in (
            ("frozen_clean", X_fit, X_val),
            ("noise_augmented", _clean_variant_mix(X_fit, train_noisy, base_seed + 1),
             _clean_variant_mix(X_val, val_noisy, base_seed + 2)),
        ):
            seed = _stable_seed(base_seed, classifier_name, protocol, args.model_seed)
            clf, train_manifest = _train_classifier(
                args, classifier_name, protocol, "none", fit_source, y_fit,
                val_source, y_val, device, window, seed,
            )
            trained[protocol][classifier_name] = clf
            ckpt = _atomic_pickle_dump(
                clf, checkpoint_root / protocol / "none" / classifier_name / "classifier.pkl"
            )
            train_manifest["checkpoint"] = ckpt
            manifest["training"][f"{protocol}/none/{classifier_name}"] = train_manifest
            atomic_json_dump(manifest, manifest_path)

    for denoiser in args.denoisers:
        denoised_fit, denoised_fit_meta = _denoise_mix(
            train_noisy, args.noise_types, _stable_seed(base_seed, "train_aug"),
            denoiser, args.task, device, args.denoise_batch_size,
        )
        denoised_val, denoised_val_meta = _denoise_mix(
            val_noisy, args.noise_types, _stable_seed(base_seed, "val_aug"),
            denoiser, args.task, device, args.denoise_batch_size,
        )
        manifest.setdefault("denoiser_aware_training", {})[denoiser] = {
            "fit": denoised_fit_meta,
            "validation": denoised_val_meta,
        }
        trained["denoiser_aware"][denoiser] = {}
        for classifier_name in args.classifiers:
            seed = _stable_seed(base_seed, classifier_name, "denoiser_aware", denoiser, args.model_seed)
            clf, train_manifest = _train_classifier(
                args, classifier_name, "denoiser_aware", denoiser,
                _clean_variant_mix(X_fit, denoised_fit, base_seed + 3), y_fit,
                _clean_variant_mix(X_val, denoised_val, base_seed + 4), y_val,
                device, window, seed,
            )
            trained["denoiser_aware"][denoiser][classifier_name] = clf
            ckpt = _atomic_pickle_dump(
                clf, checkpoint_root / "denoiser_aware" / denoiser / classifier_name / "classifier.pkl"
            )
            train_manifest["checkpoint"] = ckpt
            manifest["training"][f"denoiser_aware/{denoiser}/{classifier_name}"] = train_manifest
            atomic_json_dump(manifest, manifest_path)
        del denoised_fit, denoised_val

    manifest["status"] = "evaluating"
    atomic_json_dump(manifest, manifest_path)
    for classifier_name in args.classifiers:
        clean_entry = {}
        clean_entry["frozen_clean"] = _predict_metrics(
            trained["frozen_clean"][classifier_name], X_test, y_test, device, window
        )
        clean_entry["noise_augmented"] = _predict_metrics(
            trained["noise_augmented"][classifier_name], X_test, y_test, device, window
        )
        clean_entry["denoiser_aware"] = {
            denoiser: _predict_metrics(
                trained["denoiser_aware"][denoiser][classifier_name],
                X_test, y_test, device, window,
            )
            for denoiser in args.denoisers
        }
        manifest["clean"][classifier_name] = clean_entry
    atomic_json_dump(manifest, manifest_path)

    for noise_type in args.noise_types:
        injected = test_injector.inject_dB(
            X_test, noise_type, snr_db=[0.0],
            seed=_stable_seed(base_seed, "test", noise_type),
        )
        for snr_db in args.snr_levels:
            condition_key = f"{noise_type}_{float(snr_db):.1f}dB"
            scale = 10.0 ** (-0.05 * float(snr_db))
            noisy = X_test + injected["noise"] * scale
            condition = {
                "noise_type": noise_type,
                "snr_db": float(snr_db),
                "noisy_sha256": sha256_array(noisy),
                "spatial_model": injected["spatial_model"],
                "spatial_mixing_sha256": injected["spatial_mixing_sha256"],
                "artifact_epoch_synthesis": injected["artifact_epoch_synthesis"],
                "noisy": {},
                "denoisers": {},
            }
            for classifier_name in args.classifiers:
                condition["noisy"][classifier_name] = {
                    "frozen_clean": _predict_metrics(
                        trained["frozen_clean"][classifier_name], noisy, y_test, device, window
                    ),
                    "noise_augmented": _predict_metrics(
                        trained["noise_augmented"][classifier_name], noisy, y_test, device, window
                    ),
                }
            for denoiser in args.denoisers:
                denoised = denoise_overlap_add(
                    noisy, denoiser, noise_type, args.task, False, device,
                    trial_batch_size=args.denoise_batch_size,
                )
                from denoisers.inference import clear_cache
                clear_cache()
                denoiser_entry = {
                    "denoised_sha256": sha256_array(denoised),
                    "signal_metrics": compute_all_signal_metrics(
                        noisy, denoised, X_test, sfreq=256.0
                    ),
                    "classifiers": {},
                }
                for classifier_name in args.classifiers:
                    denoiser_entry["classifiers"][classifier_name] = {
                        "frozen_clean": _predict_metrics(
                            trained["frozen_clean"][classifier_name], denoised, y_test, device, window
                        ),
                        "noise_augmented": _predict_metrics(
                            trained["noise_augmented"][classifier_name], denoised, y_test, device, window
                        ),
                        "denoiser_aware": _predict_metrics(
                            trained["denoiser_aware"][denoiser][classifier_name],
                            denoised, y_test, device, window,
                        ),
                    }
                condition["denoisers"][denoiser] = denoiser_entry
                del denoised
            manifest["conditions"][condition_key] = condition
            atomic_json_dump(manifest, manifest_path)
            print(f"evaluated {args.task}/{args.paradigm}/{_split_id(args)} {condition_key}", flush=True)
            del noisy

    manifest["status"] = "complete"
    manifest["finished_at"] = datetime.now().isoformat()
    manifest["array_records"] = {
        "y_true": atomic_save_array(y_test.astype(np.int64), result_dir / "y_true.npy"),
    }
    atomic_json_dump(manifest, manifest_path)
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    lock.close()
    print(f"complete result={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
