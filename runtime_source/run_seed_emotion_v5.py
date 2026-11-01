#!/usr/bin/env python3
"""Train and evaluate SEED emotion decoders using immutable v5 inputs."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import pickle
import platform
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import scipy
import sklearn
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import compute_task_metrics, compute_utility_metrics
from protocols.experiment_v2 import _stable_seed
from protocols.experiment_v3 import _classifier_kwargs, _train_one
from run_benchmark_v2 import DEFAULT_DENOISERS
from utils.prepared_cache_v4 import (
    atomic_json_dump,
    atomic_save_array,
    exclusive_lock,
    load_array,
    sha256_array,
    sha256_file,
    sha256_json,
)


PIPELINE_REVISION = "5.0_seed_emotion_subject_group_prepared_cache_v1"
RESULT_SCHEMA_REVISION = "5.1_seed_emotion_prediction_artifacts_utility_v1"
PROTOCOLS = ("frozen_clean", "noise_augmented", "denoiser_aware")
TASK_NAME = "seed_emotion"
CLASSIFIERS = ("EEGNetRef", "DeepConvNet", "FBCNet", "TSception")


def _atomic_pickle_dump(value: Any, path: Path) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.partial-", suffix=".pkl",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[TASK_NAME], default=TASK_NAME)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--classifier", nargs="+", default=["all"])
    parser.add_argument("--denoisers", nargs="+", default=["all"])
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--eegnet-batch-size", type=int, default=192)
    parser.add_argument("--deepconvnet-batch-size", type=int, default=160)
    parser.add_argument("--fbcnet-batch-size", type=int, default=80)
    parser.add_argument("--tsception-batch-size", type=int, default=192)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--save-dir", type=Path, default=Path("results_v5_formal"))
    parser.add_argument("--run-id")
    parser.add_argument(
        "--min-available-memory-gib", type=float, default=20.0,
        help="Refuse classifier training below this host-memory threshold",
    )
    parser.set_defaults(verify_cache_hashes=True)
    parser.add_argument(
        "--skip-cache-hash-verification", dest="verify_cache_hashes",
        action="store_false", help="Diagnostic only; formal runs verify inputs",
    )
    return parser.parse_args()


def _require_available_memory(minimum_gib: float) -> None:
    meminfo = Path("/proc/meminfo")
    if minimum_gib <= 0 or not meminfo.is_file():
        return
    values = {}
    for line in meminfo.read_text(encoding="ascii").splitlines():
        key, value = line.split(":", 1)
        values[key] = int(value.strip().split()[0])
    available_gib = values["MemAvailable"] / 1024.0 ** 2
    if available_gib < minimum_gib:
        raise RuntimeError(
            f"Classifier runner requires {minimum_gib:.1f} GiB available; "
            f"server currently has {available_gib:.1f} GiB"
        )


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _classifier_code_identity(classifier_name: str) -> Dict[str, str]:
    paths = [
        PROJECT_ROOT / "classifiers" / "models.py",
        PROJECT_ROOT / "protocols" / "experiment_v3.py",
        PROJECT_ROOT / "run_seed_emotion_v5.py",
    ]
    external = {
        "EEGNetRef": "eegnet_ref.py",
        "DeepConvNet": "deepconvnet.py",
        "FBCNet": "fbcnet.py",
    }
    if classifier_name in external:
        paths.append(
            PROJECT_ROOT / "classifiers" / "external" / external[classifier_name]
        )
    if classifier_name == "TSception":
        paths.append(
            PROJECT_ROOT / "classifiers" / "task_specific" / "tsception.py"
        )
    return {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in paths
    }


def _training_dependency(
    fold_manifest: Mapping[str, Any],
    classifier_name: str,
    protocol: str,
    model_name: str,
    train_record: Mapping[str, Any],
    validation_record: Mapping[str, Any],
    train_label_record: Mapping[str, Any],
    validation_label_record: Mapping[str, Any],
    train_uid_record: Mapping[str, Any],
    validation_uid_record: Mapping[str, Any],
    kwargs: Mapping[str, Any],
    seed: int,
) -> Dict[str, Any]:
    return {
        "pipeline_revision": PIPELINE_REVISION,
        "fold_content_sha256": fold_manifest["fold_content_sha256"],
        "classifier": classifier_name,
        "protocol": protocol,
        "denoiser": model_name,
        "train_sha256": train_record["sha256"],
        "validation_sha256": validation_record["sha256"],
        "train_labels_sha256": train_label_record["sha256"],
        "validation_labels_sha256": validation_label_record["sha256"],
        "train_uid_sha256": train_uid_record["sha256"],
        "validation_uid_sha256": validation_uid_record["sha256"],
        "classifier_kwargs": {
            key: value for key, value in kwargs.items() if key != "device"
        },
        "seed": int(seed),
        "code_sha256": _classifier_code_identity(classifier_name),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "deterministic": True,
        },
    }


def _train_or_load(
    checkpoint_dir: Path,
    dependency: Dict[str, Any],
    classifier_name: str,
    kwargs: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    seed: int,
):
    dependency_sha256 = sha256_json(dependency)
    checkpoint_dir = checkpoint_dir / dependency_sha256
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = checkpoint_dir / "manifest.json"
    with exclusive_lock(checkpoint_dir / ".build.lock", wait=True):
        if manifest_path.is_file():
            manifest = _read_json(manifest_path)
            if (
                manifest.get("status") != "complete"
                or manifest.get("dependency_sha256") != dependency_sha256
            ):
                raise ValueError(
                    f"Classifier checkpoint is incomplete or mismatched: "
                    f"{checkpoint_dir}"
                )
            classifier = _load_pickle(checkpoint_dir, manifest["checkpoint"])
            return classifier, manifest
        started = time.time()
        classifier = _train_one(
            classifier_name, kwargs, X_train, y_train, X_validation,
            y_validation, seed,
        )
        checkpoint = _atomic_pickle_dump(
            classifier, checkpoint_dir / "classifier.pkl",
        )
        manifest = {
            "status": "complete",
            "dependency": dependency,
            "dependency_sha256": dependency_sha256,
            "checkpoint": checkpoint,
            "training_seconds": time.time() - started,
            "best_epoch": getattr(classifier, "best_epoch_", None),
            "best_validation_score": getattr(classifier, "best_val_score_", None),
            "completed_at": datetime.now().isoformat(),
        }
        atomic_json_dump(manifest, manifest_path)
        return classifier, manifest


def _predict_once(
    classifier_name: str, classifier, X: np.ndarray, device: str,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    predictions, probabilities = [], []
    model = getattr(classifier, "_model", None)
    if model is not None:
        model.to(device)
        classifier.device = device
    for start in range(0, len(X), batch_size):
        batch = X[start:start + batch_size]
        if classifier_name == "CSP_LDA":
            filtered = classifier._bandpass_filter(batch)
            features = classifier._extract_features(filtered)
            probability = classifier._lda.predict_proba(features)
            prediction = classifier._lda.predict(features)
        elif classifier_name == "FBCNet":
            model.eval()
            tensor = classifier._preprocess(batch).to(device)
            with torch.no_grad():
                log_probability = model(tensor)
            probability = torch.exp(log_probability).cpu().numpy()
            prediction = probability.argmax(axis=1)
        elif classifier_name == "DeepConvNet":
            logits = classifier._predict_logits(batch)
            probability = torch.softmax(logits, dim=1).cpu().numpy()
            prediction = probability.argmax(axis=1)
        elif classifier_name == "EEGNetRef":
            model.eval()
            tensor = torch.from_numpy(
                np.asarray(batch, dtype=np.float32)
            ).float().unsqueeze(1).to(device)
            with torch.no_grad():
                logits = model(tensor)
            probability = torch.softmax(logits, dim=1).cpu().numpy()
            prediction = probability.argmax(axis=1)
        elif classifier_name == "TSception":
            model.eval()
            tensor = torch.from_numpy(
                np.asarray(batch, dtype=np.float32)
            ).float().unsqueeze(1).to(device)
            with torch.no_grad():
                logits = model(tensor)
            probability = torch.softmax(logits, dim=1).cpu().numpy()
            prediction = probability.argmax(axis=1)
        else:
            raise ValueError(f"Unsupported prepared classifier: {classifier_name}")
        predictions.append(np.asarray(prediction))
        probabilities.append(np.asarray(probability))
    if model is not None:
        model.to("cpu")
        classifier.device = "cpu"
        torch.cuda.empty_cache()
    return np.concatenate(predictions), np.concatenate(probabilities)


def _relative_array_record(
    output_dir: Path, path: Path, value: np.ndarray,
) -> Dict[str, Any]:
    record = atomic_save_array(value, path)
    record["path"] = str(path.relative_to(output_dir))
    return record


def _metrics_from_predictions(
    y: np.ndarray,
    prediction: np.ndarray,
    probability: np.ndarray,
    uid: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    uid = np.asarray(uid).astype(str)
    if len(uid) != len(y) or len(set(uid.tolist())) != len(uid):
        raise ValueError("Evaluation UIDs must be unique and align with labels")
    prediction = np.asarray(prediction, dtype=np.int64)
    probability = np.asarray(probability, dtype=np.float32)
    if prediction.shape != (len(y),) or probability.shape[0] != len(y):
        raise ValueError("Prediction arrays must align with labels")
    if not np.isfinite(probability).all():
        raise ValueError("Prediction probabilities contain non-finite values")
    metrics: Dict[str, Any] = compute_task_metrics(y, prediction, probability)
    trial_key = np.asarray(
        [value.rsplit(":window", 1)[0] for value in uid], dtype=object,
    )
    trial_labels, trial_probabilities, ordered_trials = [], [], []
    for key in dict.fromkeys(trial_key.tolist()):
        index = np.flatnonzero(trial_key == key)
        labels = np.unique(y[index])
        if len(labels) != 1:
            raise AssertionError(f"A SEED trial has multiple labels: {key}")
        ordered_trials.append(key)
        trial_labels.append(int(labels[0]))
        trial_probabilities.append(probability[index].mean(axis=0))
    trial_y = np.asarray(trial_labels, dtype=np.int64)
    trial_probability = np.asarray(trial_probabilities)
    trial_prediction = trial_probability.argmax(axis=1)
    metrics["trial_level"] = compute_task_metrics(
        trial_y, trial_prediction, trial_probability,
    )
    subjects = np.asarray([value.split(":")[2] for value in uid], dtype=object)
    trial_subjects = np.asarray(
        [value.split(":")[2] for value in ordered_trials], dtype=object,
    )
    metrics["subject_level"] = {}
    for subject in dict.fromkeys(subjects.tolist()):
        window_index = np.flatnonzero(subjects == subject)
        subject_trial_index = np.flatnonzero(trial_subjects == subject)
        metrics["subject_level"][subject] = {
            "window_level": compute_task_metrics(
                y[window_index], prediction[window_index],
                probability[window_index],
            ),
            "trial_level": compute_task_metrics(
                trial_y[subject_trial_index],
                trial_prediction[subject_trial_index],
                trial_probability[subject_trial_index],
            ),
            "n_windows": int(len(window_index)),
            "n_trials": int(len(subject_trial_index)),
        }
    metrics["n_windows"] = int(len(y))
    metrics["n_trials"] = int(len(trial_y))
    metrics["n_subjects"] = int(len(metrics["subject_level"]))
    trial_arrays = {
        "trial_uid": np.asarray(ordered_trials, dtype="<U96"),
        "trial_y_true": trial_y,
        "trial_y_pred": trial_prediction.astype(np.int64, copy=False),
        "trial_probability": trial_probability.astype(np.float32, copy=False),
    }
    return metrics, trial_arrays


def _metrics(
    classifier_name: str, classifier, X: np.ndarray, y: np.ndarray, device: str,
    uid: np.ndarray, batch_size: int = 64,
) -> Dict[str, Any]:
    prediction, probability = _predict_once(
        classifier_name, classifier, X, device, batch_size=batch_size,
    )
    metrics, _ = _metrics_from_predictions(y, prediction, probability, uid)
    return metrics


def _evaluate_with_predictions(
    *,
    output_dir: Path,
    evaluation_key: str,
    classifier_name: str,
    classifier,
    X: np.ndarray,
    y: np.ndarray,
    uid: np.ndarray,
    input_sha256: str,
    label_sha256: str,
    uid_sha256: str,
    device: str,
    batch_size: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not (len(X) == len(y) == len(uid)):
        raise ValueError(f"Evaluation length mismatch for {evaluation_key}")
    identity = {
        "result_schema_revision": RESULT_SCHEMA_REVISION,
        "pipeline_revision": PIPELINE_REVISION,
        "evaluation_key": evaluation_key,
        "classifier": classifier_name,
        "input_sha256": input_sha256,
        "labels_sha256": label_sha256,
        "uid_sha256": uid_sha256,
        "n_windows": int(len(y)),
    }
    identity_sha256 = sha256_json(identity)
    artifact_dir = output_dir / "prediction_artifacts" / identity_sha256[:20]
    manifest_path = artifact_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        if (
            manifest.get("status") != "complete"
            or manifest.get("identity_sha256") != identity_sha256
        ):
            raise ValueError(
                f"Prediction artifact is incomplete or mismatched: "
                f"{manifest_path}"
            )
        for record in manifest["arrays"].values():
            load_array(output_dir, record, verify_hash=True)
        return manifest["metrics"], {
            "manifest_path": str(manifest_path.relative_to(output_dir)),
            "manifest_sha256": sha256_file(manifest_path),
            "identity_sha256": identity_sha256,
        }

    prediction, probability = _predict_once(
        classifier_name, classifier, X, device, batch_size=batch_size,
    )
    metrics, trial_arrays = _metrics_from_predictions(
        y, prediction, probability, uid,
    )
    manifest = {
        "status": "complete",
        "identity": identity,
        "identity_sha256": identity_sha256,
        "arrays": {
            "window_uid": _relative_array_record(
                output_dir, artifact_dir / "window_uid.npy",
                np.asarray(uid).astype(str),
            ),
            "window_y_true": _relative_array_record(
                output_dir, artifact_dir / "window_y_true.npy",
                np.asarray(y, dtype=np.int64),
            ),
            "window_y_pred": _relative_array_record(
                output_dir, artifact_dir / "window_y_pred.npy",
                np.asarray(prediction, dtype=np.int64),
            ),
            "window_probability": _relative_array_record(
                output_dir, artifact_dir / "window_probability.npy",
                np.asarray(probability, dtype=np.float32),
            ),
            "trial_uid": _relative_array_record(
                output_dir, artifact_dir / "trial_uid.npy",
                trial_arrays["trial_uid"],
            ),
            "trial_y_true": _relative_array_record(
                output_dir, artifact_dir / "trial_y_true.npy",
                trial_arrays["trial_y_true"],
            ),
            "trial_y_pred": _relative_array_record(
                output_dir, artifact_dir / "trial_y_pred.npy",
                trial_arrays["trial_y_pred"],
            ),
            "trial_probability": _relative_array_record(
                output_dir, artifact_dir / "trial_probability.npy",
                trial_arrays["trial_probability"],
            ),
        },
        "metrics": metrics,
        "completed_at": datetime.now().isoformat(),
    }
    atomic_json_dump(manifest, manifest_path)
    return metrics, {
        "manifest_path": str(manifest_path.relative_to(output_dir)),
        "manifest_sha256": sha256_file(manifest_path),
        "identity_sha256": identity_sha256,
    }


def _task_metric_view(metrics: Mapping[str, Any]) -> Dict[str, float]:
    task_keys = {
        "accuracy", "balanced_accuracy", "macro_f1", "kappa",
        "auc", "average_precision", "sensitivity", "specificity",
    }
    return {
        key: float(value)
        for key, value in metrics.items()
        if (
            value is not None
            and isinstance(value, (int, float, np.floating))
            and (key in task_keys or key.startswith("f1_class_"))
        )
    }


def _utility_summary(
    clean_metrics: Mapping[str, Any],
    noisy_metrics: Mapping[str, Any],
    denoised_metrics: Mapping[str, Any],
) -> Dict[str, Any]:
    output = {
        "window_level": compute_utility_metrics(
            _task_metric_view(clean_metrics),
            _task_metric_view(noisy_metrics),
            _task_metric_view(denoised_metrics),
        )
    }
    if (
        isinstance(clean_metrics.get("trial_level"), Mapping)
        and isinstance(noisy_metrics.get("trial_level"), Mapping)
        and isinstance(denoised_metrics.get("trial_level"), Mapping)
    ):
        output["trial_level"] = compute_utility_metrics(
            _task_metric_view(clean_metrics["trial_level"]),
            _task_metric_view(noisy_metrics["trial_level"]),
            _task_metric_view(denoised_metrics["trial_level"]),
        )
    return output


def _checkpoint_path(
    output_dir: Path, protocol: str, classifier: str, model: str = "none",
) -> Path:
    return output_dir / "classifier_checkpoints" / protocol / model / classifier


def _hold_process_lock(path: Path):
    """Keep an advisory lock held for the lifetime of this runner process."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        handle.close()
        raise RuntimeError(f"This result shard is already running: {path}") from error
    return handle


def main() -> None:
    args = parse_args()
    _require_available_memory(args.min_available_memory_gib)
    for name in (
        "eegnet_batch_size", "deepconvnet_batch_size", "fbcnet_batch_size",
        "tsception_batch_size", "eval_batch_size",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    classifier_names = (
        list(CLASSIFIERS) if args.classifier == ["all"]
        else args.classifier
    )
    unsupported = sorted(set(classifier_names) - set(CLASSIFIERS))
    if unsupported:
        raise ValueError(f"Unsupported classifiers: {unsupported}")
    denoiser_names = (
        DEFAULT_DENOISERS if args.denoisers == ["all"] else args.denoisers
    )
    fold_dir = args.cache_dir / "folds" / f"fold_{args.fold}"
    fold_manifest = _read_json(fold_dir / "manifest.json")
    if fold_manifest.get("status") != "data_complete":
        raise RuntimeError(f"Prepared fold data are incomplete: {fold_dir}")
    if fold_manifest.get("task") != args.task:
        raise ValueError("Prepared cache task mismatch")
    if fold_manifest.get("pipeline_revision") != PIPELINE_REVISION:
        raise ValueError("Prepared fold pipeline revision mismatch")
    root_manifest = _read_json(args.cache_dir / "manifest.json")
    registered_fold = root_manifest.get("folds", {}).get(f"fold_{args.fold}")
    if (
        root_manifest.get("identity", {}).get("task") != args.task
        or registered_fold is None
        or registered_fold.get("fold_content_sha256")
        != fold_manifest.get("fold_content_sha256")
    ):
        raise ValueError("Root-to-fold prepared cache linkage is invalid")
    arrays = fold_manifest["arrays"]
    get = lambda name: load_array(
        fold_dir, arrays[name], verify_hash=args.verify_cache_hashes,
    )
    y_fit, y_validation, y_test = (
        get("fit_labels"), get("validation_labels"), get("test_labels")
    )
    test_uid = get("test_trial_uid")
    clean_fit, clean_validation, clean_test = (
        get("fit_clean"), get("validation_clean"), get("test_clean")
    )
    noise_aug_fit = get("fit_noise_augmented_mix")
    noise_aug_validation = get("validation_noise_augmented_mix")
    device = f"cuda:{args.gpu}"
    epochs, patience = args.epochs, args.patience
    classifier_kwargs = {
        "CSP_LDA": {"sfreq": 256},
        "EEGNetRef": {
            "C1": 128, "epochs": epochs, "lr": 1e-3,
            "batch_size": args.eegnet_batch_size, "patience": patience,
        },
        "DeepConvNet": {
            "epochs": epochs, "lr": 1e-3,
            "batch_size": args.deepconvnet_batch_size, "patience": patience,
        },
        "FBCNet": {
            "epochs": epochs, "lr": 1e-3,
            "batch_size": args.fbcnet_batch_size,
            "sfreq": 256, "patience": patience,
        },
        "TSception": {
            "epochs": epochs, "lr": 1e-3,
            "batch_size": args.tsception_batch_size,
            "sampling_rate": 256, "num_T": 15, "num_S": 15,
            "hidden": 32, "dropout_rate": 0.5, "variant": "TSception",
        },
    }
    denoiser_manifests: Dict[str, Dict[str, Any]] = {}
    for model_name in denoiser_names:
        model_dir = fold_dir / "denoisers" / model_name
        manifest = _read_json(model_dir / "manifest.json")
        dependency = manifest.get("dependency", {})
        if (
            manifest.get("status") != "complete"
            or dependency.get("pipeline_revision") != PIPELINE_REVISION
            or dependency.get("fold_content_sha256")
            != fold_manifest.get("fold_content_sha256")
            or dependency.get("checkpoint_identity", {}).get("model")
            != model_name
        ):
            raise ValueError(f"Denoiser cache linkage is invalid: {model_dir}")
        if manifest.get("content_sha256") != sha256_json({
            "dependency_sha256": manifest["dependency_sha256"],
            "arrays": manifest["arrays"],
            "test_outputs": manifest["test_outputs"],
        }):
            raise ValueError(f"Denoiser manifest content hash mismatch: {model_dir}")
        denoiser_manifests[model_name] = manifest
    denoiser_shard = sha256_json(denoiser_names)[:10]
    run_id = args.run_id or (
        f"formal_v5_{args.task}_fold{args.fold}_models_{denoiser_shard}"
    )
    output_dir = args.save_dir / args.task / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    result_lock = _hold_process_lock(output_dir / ".run.lock")
    checkpoint_root = (
        args.save_dir / args.task / f"fold_{args.fold}_shared_checkpoints"
    )
    result_path = output_dir / "protocols_v5_prepared.json"
    result_identity = {
        "schema_version": 5,
        "pipeline_revision": PIPELINE_REVISION,
        "result_schema_revision": RESULT_SCHEMA_REVISION,
        "task": args.task,
        "fold": args.fold,
        "fold_content_sha256": fold_manifest["fold_content_sha256"],
        "classifiers": classifier_names,
        "denoisers": denoiser_names,
        "epochs": epochs,
        "patience": patience,
        "classifier_kwargs": classifier_kwargs,
        "evaluation_batch_size": args.eval_batch_size,
        "denoiser_dependencies": {
            model: denoiser_manifests[model]["dependency_sha256"]
            for model in denoiser_names
        },
        "denoiser_contents": {
            model: denoiser_manifests[model]["content_sha256"]
            for model in denoiser_names
        },
        "evaluation_code_sha256": {
            "evaluation/metrics.py": sha256_file(
                PROJECT_ROOT / "evaluation" / "metrics.py"
            ),
            "run_seed_emotion_v5.py": sha256_file(
                PROJECT_ROOT / "run_seed_emotion_v5.py"
            ),
        },
        "test_input_sha256": {
            "clean": arrays["test_clean"]["sha256"],
            "labels": arrays["test_labels"]["sha256"],
            "uid": arrays["test_trial_uid"]["sha256"],
            "residuals": {
                noise: fold_manifest["test_corruptions"][noise][
                    "base_residual"
                ]["sha256"]
                for noise in fold_manifest["noise_types"]
            },
        },
    }
    result_identity_sha256 = sha256_json(result_identity)
    if result_path.is_file():
        results = _read_json(result_path)
        if results.get("identity_sha256") != result_identity_sha256:
            raise ValueError("Result identity changed; use a new run id")
    else:
        results = {
            **result_identity,
            "identity_sha256": result_identity_sha256,
            "status": "training",
            "started_at": datetime.now().isoformat(),
            "training": {},
            "clean": {},
            "conditions": {},
            "prediction_artifacts": {},
        }
        atomic_json_dump(results, result_path)
    results.setdefault("prediction_artifacts", {})

    def evaluate(
        evaluation_key: str,
        classifier_name: str,
        classifier,
        X: np.ndarray,
        input_sha256: str,
    ) -> Dict[str, Any]:
        metrics, artifact = _evaluate_with_predictions(
            output_dir=output_dir,
            evaluation_key=evaluation_key,
            classifier_name=classifier_name,
            classifier=classifier,
            X=X,
            y=y_test,
            uid=test_uid,
            input_sha256=input_sha256,
            label_sha256=arrays["test_labels"]["sha256"],
            uid_sha256=arrays["test_trial_uid"]["sha256"],
            device=device,
            batch_size=args.eval_batch_size,
        )
        results["prediction_artifacts"][evaluation_key] = artifact
        return metrics

    trained: Dict[str, Dict[str, Any]] = {
        "frozen_clean": {}, "noise_augmented": {}, "denoiser_aware": {},
    }
    for classifier_name in classifier_names:
        kwargs = _classifier_kwargs(
            classifier_kwargs[classifier_name], clean_fit, y_fit, device,
        )
        for protocol, X_train, X_val in (
            ("frozen_clean", clean_fit, clean_validation),
            ("noise_augmented", noise_aug_fit, noise_aug_validation),
        ):
            seed = _stable_seed(
                int(fold_manifest["plan"]["fold_seed"]), classifier_name,
                protocol,
            )
            dependency = _training_dependency(
                fold_manifest, classifier_name, protocol, "none",
                arrays["fit_clean"] if protocol == "frozen_clean" else arrays["fit_noise_augmented_mix"],
                arrays["validation_clean"] if protocol == "frozen_clean" else arrays["validation_noise_augmented_mix"],
                arrays["fit_labels"], arrays["validation_labels"],
                arrays["fit_trial_uid"], arrays["validation_trial_uid"],
                kwargs, seed,
            )
            classifier, training_manifest = _train_or_load(
                _checkpoint_path(checkpoint_root, protocol, classifier_name),
                dependency, classifier_name, kwargs, X_train, y_fit, X_val,
                y_validation, seed,
            )
            trained[protocol][classifier_name] = classifier
            results["training"][f"{protocol}/{classifier_name}"] = {
                "dependency_sha256": training_manifest["dependency_sha256"],
                "training_seconds": training_manifest["training_seconds"],
                "best_epoch": training_manifest["best_epoch"],
            }
            atomic_json_dump(results, result_path)

    for model_name in denoiser_names:
        model_dir = fold_dir / "denoisers" / model_name
        denoiser_manifest = denoiser_manifests[model_name]
        fit_record = denoiser_manifest["arrays"]["fit_denoiser_aware_mix"]
        validation_record = denoiser_manifest["arrays"][
            "validation_denoiser_aware_mix"
        ]
        X_fit = load_array(
            model_dir, fit_record, verify_hash=args.verify_cache_hashes,
        )
        X_validation = load_array(
            model_dir, validation_record, verify_hash=args.verify_cache_hashes,
        )
        trained["denoiser_aware"][model_name] = {}
        for classifier_name in classifier_names:
            kwargs = _classifier_kwargs(
                classifier_kwargs[classifier_name], clean_fit, y_fit, device,
            )
            seed = _stable_seed(
                int(fold_manifest["plan"]["fold_seed"]), classifier_name,
                "denoiser_aware", model_name,
            )
            dependency = _training_dependency(
                fold_manifest, classifier_name, "denoiser_aware", model_name,
                fit_record, validation_record, arrays["fit_labels"],
                arrays["validation_labels"], arrays["fit_trial_uid"],
                arrays["validation_trial_uid"], kwargs, seed,
            )
            classifier, training_manifest = _train_or_load(
                _checkpoint_path(
                    checkpoint_root, "denoiser_aware", classifier_name, model_name,
                ),
                dependency, classifier_name, kwargs, X_fit, y_fit,
                X_validation, y_validation, seed,
            )
            trained["denoiser_aware"][model_name][classifier_name] = classifier
            results["training"][
                f"denoiser_aware/{model_name}/{classifier_name}"
            ] = {
                "dependency_sha256": training_manifest["dependency_sha256"],
                "training_seconds": training_manifest["training_seconds"],
                "best_epoch": training_manifest["best_epoch"],
            }
            atomic_json_dump(results, result_path)

    results["status"] = "evaluating"
    atomic_json_dump(results, result_path)
    for classifier_name in classifier_names:
        clean_entry = results["clean"].setdefault(classifier_name, {})
        for protocol in ("frozen_clean", "noise_augmented"):
            evaluation_key = f"clean/{classifier_name}/{protocol}"
            if (
                protocol not in clean_entry
                or evaluation_key not in results["prediction_artifacts"]
            ):
                clean_entry[protocol] = evaluate(
                    evaluation_key,
                    classifier_name,
                    trained[protocol][classifier_name],
                    clean_test,
                    arrays["test_clean"]["sha256"],
                )
        aware_clean = clean_entry.setdefault("denoiser_aware", {})
        for model_name in denoiser_names:
            evaluation_key = (
                f"clean/{classifier_name}/denoiser_aware/{model_name}"
            )
            if (
                model_name not in aware_clean
                or evaluation_key not in results["prediction_artifacts"]
            ):
                aware_clean[model_name] = evaluate(
                    evaluation_key,
                    classifier_name,
                    trained["denoiser_aware"][model_name][classifier_name],
                    clean_test,
                    arrays["test_clean"]["sha256"],
                )
        atomic_json_dump(results, result_path)

    for noise_type in fold_manifest["noise_types"]:
        residual = load_array(
            fold_dir,
            fold_manifest["test_corruptions"][noise_type]["base_residual"],
            verify_hash=args.verify_cache_hashes,
        )
        for snr_db in fold_manifest["snr_levels"]:
            key = f"{noise_type}_{float(snr_db):.1f}dB"
            condition = results["conditions"].setdefault(key, {
                "noise_type": noise_type,
                "snr_db": float(snr_db),
                "base_residual_sha256": fold_manifest["test_corruptions"][noise_type]["base_residual"]["sha256"],
                "noisy": {},
                "denoisers": {},
            })
            noisy = clean_test + residual * 10.0 ** (-.05 * float(snr_db))
            noisy_sha256 = sha256_array(noisy)
            for classifier_name in classifier_names:
                noisy_entry = condition["noisy"].setdefault(
                    classifier_name, {},
                )
                for protocol in ("frozen_clean", "noise_augmented"):
                    evaluation_key = (
                        f"condition/{key}/noisy/{classifier_name}/{protocol}"
                    )
                    if (
                        protocol not in noisy_entry
                        or evaluation_key not in results["prediction_artifacts"]
                    ):
                        noisy_entry[protocol] = evaluate(
                            evaluation_key,
                            classifier_name,
                            trained[protocol][classifier_name],
                            noisy,
                            noisy_sha256,
                        )
                aware_noisy = noisy_entry.setdefault("denoiser_aware", {})
                for model_name in denoiser_names:
                    evaluation_key = (
                        f"condition/{key}/noisy/{classifier_name}/"
                        f"denoiser_aware/{model_name}"
                    )
                    if (
                        model_name not in aware_noisy
                        or evaluation_key not in results["prediction_artifacts"]
                    ):
                        aware_noisy[model_name] = evaluate(
                            evaluation_key,
                            classifier_name,
                            trained["denoiser_aware"][model_name][classifier_name],
                            noisy,
                            noisy_sha256,
                        )
            for model_name in denoiser_names:
                denoiser_entry = condition["denoisers"].setdefault(
                    model_name, {"classifiers": {}},
                )
                model_dir = fold_dir / "denoisers" / model_name
                model_manifest = denoiser_manifests[model_name]
                output_entry = model_manifest["test_outputs"][noise_type][
                    f"{float(snr_db):.1f}dB"
                ]
                denoised = load_array(
                    model_dir, output_entry["denoised"],
                    verify_hash=args.verify_cache_hashes,
                )
                denoiser_entry["denoised_sha256"] = output_entry["denoised"]["sha256"]
                denoiser_entry["signal_metrics"] = output_entry["signal_metrics"]
                for classifier_name in classifier_names:
                    classifier_entry = denoiser_entry["classifiers"].setdefault(
                        classifier_name, {},
                    )
                    for protocol in PROTOCOLS:
                        evaluation_key = (
                            f"condition/{key}/denoised/{model_name}/"
                            f"{classifier_name}/{protocol}"
                        )
                        if (
                            protocol not in classifier_entry
                            or evaluation_key
                            not in results["prediction_artifacts"]
                        ):
                            classifier = (
                                trained[protocol][classifier_name]
                                if protocol != "denoiser_aware"
                                else trained[protocol][model_name][classifier_name]
                            )
                            classifier_entry[protocol] = evaluate(
                                evaluation_key,
                                classifier_name,
                                classifier,
                                denoised,
                                output_entry["denoised"]["sha256"],
                            )
                            if "utility" in classifier_entry:
                                classifier_entry["utility"].pop(protocol, None)
                        if (
                            "utility" in classifier_entry
                            and protocol in classifier_entry["utility"]
                        ):
                            continue
                        clean_metrics = (
                            results["clean"][classifier_name][protocol]
                            if protocol != "denoiser_aware"
                            else results["clean"][classifier_name][
                                "denoiser_aware"
                            ][model_name]
                        )
                        noisy_metrics = (
                            condition["noisy"][classifier_name][protocol]
                            if protocol != "denoiser_aware"
                            else condition["noisy"][classifier_name][
                                "denoiser_aware"
                            ][model_name]
                        )
                        classifier_entry.setdefault("utility", {})[
                            protocol
                        ] = _utility_summary(
                            clean_metrics, noisy_metrics,
                            classifier_entry[protocol],
                        )
            del noisy
            atomic_json_dump(results, result_path)
            print(f"evaluated condition={key}", flush=True)

    results["status"] = "complete"
    results["finished_at"] = datetime.now().isoformat()
    atomic_json_dump(results, result_path)
    fcntl.flock(result_lock.fileno(), fcntl.LOCK_UN)
    result_lock.close()
    print(f"v5 status=complete results={result_path}")


if __name__ == "__main__":
    main()
