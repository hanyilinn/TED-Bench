"""Fold-first downstream protocols with shared corruption/denoising outputs."""
import hashlib
import inspect
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from classifiers.models import get_classifier
from evaluation.metrics import compute_all_signal_metrics, compute_task_metrics
from protocols.experiment_v2 import (
    _atomic_json_dump,
    _bandpass_all,
    _predict_batched,
    _small_metadata,
    _stable_seed,
    _stratified_cap,
    _unpack_split,
)
from utils.denoising_windows import OLA_METADATA, denoise_overlap_add
from utils.noise_injector_v2 import NoiseInjectorV2


PROTOCOLS = ("frozen_clean", "noise_augmented", "denoiser_aware")


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.shape).encode())
    digest.update(str(contiguous.dtype).encode())
    digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def _reset_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _train_validation_split(
    X: np.ndarray,
    y: np.ndarray,
    train_subjects: List[str],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Hold out complete training subjects for model selection."""
    n_subjects = len(train_subjects)
    if n_subjects >= 2 and len(y) % n_subjects == 0:
        per_subject = len(y) // n_subjects
        validation_position = int(seed % n_subjects)
        start = validation_position * per_subject
        validation_indices = np.arange(start, start + per_subject)
        fit_mask = np.ones(len(y), dtype=bool)
        fit_mask[validation_indices] = False
        return (
            X[fit_mask], y[fit_mask], X[validation_indices], y[validation_indices],
            {
                "method": "held_out_training_subject",
                "validation_subjects": [str(train_subjects[validation_position])],
            },
        )
    raise ValueError(
        "MI subject blocks are not recoverable; refusing a trial-wise validation "
        "split that could leak subject identity"
    )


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


def _classifier_kwargs(base_kwargs: dict, X: np.ndarray, y: np.ndarray, device: str):
    return {
        "n_channels": X.shape[1],
        "n_timepoints": X.shape[2],
        "n_classes": len(np.unique(y)),
        **base_kwargs,
        "device": device,
    }


def _train_one(
    classifier_name: str,
    kwargs: dict,
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
):
    _reset_seed(seed)
    classifier = get_classifier(classifier_name, **kwargs)
    _fit_classifier(classifier, X, y, X_val, y_val)
    # Keeping every protocol/model resident on a 10 GB GPU scales as
    # O(n_denoisers * n_decoders) and can fail late in a multi-day fold.
    if getattr(classifier, "_model", None) is not None:
        classifier._model.to("cpu")
        classifier.device = "cpu"
        torch.cuda.empty_cache()
    return classifier


def _clean_variant_mix(
    clean: np.ndarray, variant: np.ndarray, seed: int
) -> np.ndarray:
    """Fixed-size 50/50 clean/variant training mixture.

    Keeping the original sample count avoids a 2x host-memory expansion on
    OpenBMI while ensuring that both domains participate in every epoch.
    """
    if clean.shape != variant.shape:
        raise ValueError("clean and variant training arrays must align")
    rng = np.random.RandomState(seed)
    use_variant = np.zeros(len(clean), dtype=bool)
    use_variant[rng.permutation(len(clean))[:len(clean) // 2]] = True
    mixed = clean.copy()
    mixed[use_variant] = variant[use_variant]
    return mixed


def _balanced_mixed_corruption(
    clean_raw: np.ndarray,
    noise_types: List[str],
    snr_levels: List[float],
    injector: NoiseInjectorV2,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Give every training trial one balanced type and one sampled SNR."""
    rng = np.random.RandomState(seed)
    assignment = np.tile(np.arange(len(noise_types)), int(np.ceil(len(clean_raw) / len(noise_types))))
    rng.shuffle(assignment)
    assignment = assignment[:len(clean_raw)]
    selected_snr = rng.choice(np.asarray(snr_levels, dtype=float), size=len(clean_raw))
    clean = np.empty_like(clean_raw, dtype=np.float32)
    noisy = np.empty_like(clean_raw, dtype=np.float32)
    manifests = {}
    for type_index, noise_type in enumerate(noise_types):
        indices = np.flatnonzero(assignment == type_index)
        result = injector.inject_dB(
            clean_raw[indices], noise_type, snr_db=[0.0],
            seed=_stable_seed(seed, noise_type),
        )
        clean[indices] = result["clean"]
        scale = 10.0 ** (-.05 * selected_snr[indices])
        noisy[indices] = result["clean"] + result["noise"] * scale[:, None, None]
        manifests[noise_type] = {
            "n_trials": int(len(indices)),
            "spatial_model": result["spatial_model"],
            "spatial_mixing_sha256": result["spatial_mixing_sha256"],
        }
    return clean, noisy, {
        "corruption_sha256": _array_sha256(noisy),
        "snr_sampling": "uniform_over_configured_levels",
        "artifact_assignment": "balanced_then_shuffled",
        "artifact_partition": injector.artifact_partition,
        "types": manifests,
    }


def _denoise_mixed(
    noisy: np.ndarray,
    noise_types: List[str],
    seed: int,
    model_name: str,
    task_name: str,
    device: str,
) -> np.ndarray:
    rng = np.random.RandomState(seed)
    assignment = np.tile(np.arange(len(noise_types)), int(np.ceil(len(noisy) / len(noise_types))))
    rng.shuffle(assignment)
    assignment = assignment[:len(noisy)]
    output = np.empty_like(noisy, dtype=np.float32)
    for type_index, noise_type in enumerate(noise_types):
        indices = np.flatnonzero(assignment == type_index)
        output[indices] = denoise_overlap_add(
            noisy[indices], model_name, noise_type, task_name, False, device
        )
    return output


def _metrics(classifier, X: np.ndarray, y: np.ndarray, device: str):
    model = getattr(classifier, "_model", None)
    if model is not None:
        model.to(device)
        classifier.device = device
    prediction, probability = _predict_batched(classifier, X)
    metrics = compute_task_metrics(y, prediction, probability)
    if model is not None:
        model.to("cpu")
        classifier.device = "cpu"
        torch.cuda.empty_cache()
    return metrics


def run_protocols_v3(
    task_loader,
    test_injector: NoiseInjectorV2,
    train_injector: NoiseInjectorV2,
    denoiser_names: List[str],
    noise_types: List[str],
    snr_levels: List[float],
    classifier_names: List[str],
    classifier_kwargs: Dict[str, dict],
    task_name: str,
    device: str,
    save_dir: Path,
    split_method: str,
    cv: str,
    seed: int = 42,
    sfreq: float = 256.0,
    max_folds: Optional[int] = None,
    max_train_windows: Optional[int] = 20000,
    max_test_windows: Optional[int] = 5000,
    fold_indices: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Run all three protocols while materializing each condition only once."""
    result_path = Path(save_dir) / "protocols_v3_shared.json"
    requested_folds = sorted(set(fold_indices)) if fold_indices is not None else None
    new_results = {
        "schema_version": 3,
        "status": "running",
        "task": task_name,
        "evaluation_mode": "artifact_specific_oracle_type_controlled_benchmark",
        "protocols": list(PROTOCOLS),
        "classifiers": classifier_names,
        "denoisers": denoiser_names,
        "noise_types": noise_types,
        "snr_levels": [float(value) for value in snr_levels],
        "seed": int(seed),
        "requested_fold_indices": requested_folds,
        "artifact_train_manifest": train_injector.partition_manifest,
        "artifact_test_manifest": test_injector.partition_manifest,
        "denoising_window": OLA_METADATA,
        "condition_materialization": "once_per_fold_condition_in_memory_with_sha256",
        "started_at": datetime.now().isoformat(),
        "folds": {},
        "failures": [],
    }
    if result_path.exists():
        with open(result_path) as handle:
            results = json.load(handle)
        identity_fields = (
            "schema_version", "task", "protocols", "classifiers", "denoisers",
            "noise_types", "snr_levels", "seed", "requested_fold_indices",
        )
        mismatched = [
            field for field in identity_fields
            if results.get(field) != new_results.get(field)
        ]
        if mismatched:
            raise ValueError(
                f"Cannot resume {result_path}; configuration changed: {mismatched}"
            )
        results["status"] = "running"
        results.setdefault("resume_events", []).append(datetime.now().isoformat())
    else:
        results = new_results
    _atomic_json_dump(results, result_path)

    split_factory = getattr(task_loader, split_method)
    split_iter = split_factory(n_folds=5) if cv == "kfold" else split_factory()
    for fold_index, raw_split in enumerate(split_iter):
        if requested_folds is not None and fold_index not in requested_folds:
            continue
        if max_folds is not None and fold_index >= max_folds:
            break
        fold_name, train_subjects, test_subjects, X_train, y_train, X_test, y_test, metadata = _unpack_split(
            raw_split, f"fold_{fold_index}"
        )
        previous_fold = results["folds"].get(fold_name)
        if previous_fold and previous_fold.get("status") == "complete":
            print(f"Skipping completed {fold_name}")
            continue
        fold_seed = _stable_seed(seed, task_name, fold_name)
        X_fit, y_fit, X_val, y_val, validation_manifest = _train_validation_split(
            X_train, y_train, list(train_subjects), fold_seed
        )
        X_fit, y_fit = _stratified_cap(X_fit, y_fit, max_train_windows, fold_seed)
        val_cap = None if max_train_windows is None else max(64, max_train_windows // 5)
        X_val, y_val = _stratified_cap(X_val, y_val, val_cap, fold_seed + 1)
        X_test, y_test = _stratified_cap(X_test, y_test, max_test_windows, fold_seed + 2)

        clean_fit = _bandpass_all(train_injector, X_fit)
        clean_val = _bandpass_all(train_injector, X_val)
        clean_test = _bandpass_all(test_injector, X_test)
        aug_seed = _stable_seed(fold_seed, "augmentation")
        aug_clean_fit, aug_noisy_fit, train_aug_manifest = _balanced_mixed_corruption(
            X_fit, noise_types, snr_levels, train_injector, aug_seed
        )
        aug_clean_val, aug_noisy_val, val_aug_manifest = _balanced_mixed_corruption(
            X_val, noise_types, snr_levels, train_injector, aug_seed + 1
        )

        decoders = {"frozen_clean": {}, "noise_augmented": {}, "denoiser_aware": {}}
        train_seconds = {}
        for classifier_name in classifier_names:
            kwargs = _classifier_kwargs(
                classifier_kwargs.get(classifier_name, {}), clean_fit, y_fit, device
            )
            started = time.time()
            decoders["frozen_clean"][classifier_name] = _train_one(
                classifier_name, kwargs, clean_fit, y_fit, clean_val, y_val,
                _stable_seed(fold_seed, classifier_name, "frozen_clean"),
            )
            decoders["noise_augmented"][classifier_name] = _train_one(
                classifier_name, kwargs,
                _clean_variant_mix(aug_clean_fit, aug_noisy_fit, aug_seed + 2), y_fit,
                _clean_variant_mix(aug_clean_val, aug_noisy_val, aug_seed + 3), y_val,
                _stable_seed(fold_seed, classifier_name, "noise_augmented"),
            )
            train_seconds[f"{classifier_name}/base"] = time.time() - started

        aware_training_hashes = {}
        for model_name in denoiser_names:
            denoised_fit = _denoise_mixed(
                aug_noisy_fit, noise_types, aug_seed, model_name, task_name, device
            )
            denoised_val = _denoise_mixed(
                aug_noisy_val, noise_types, aug_seed + 1, model_name, task_name, device
            )
            aware_training_hashes[model_name] = {
                "train_sha256": _array_sha256(denoised_fit),
                "validation_sha256": _array_sha256(denoised_val),
            }
            from denoisers.inference import clear_cache
            clear_cache()
            decoders["denoiser_aware"][model_name] = {}
            for classifier_name in classifier_names:
                kwargs = _classifier_kwargs(
                    classifier_kwargs.get(classifier_name, {}), clean_fit, y_fit, device
                )
                started = time.time()
                decoders["denoiser_aware"][model_name][classifier_name] = _train_one(
                    classifier_name, kwargs,
                    _clean_variant_mix(aug_clean_fit, denoised_fit, aug_seed + 2), y_fit,
                    _clean_variant_mix(aug_clean_val, denoised_val, aug_seed + 3), y_val,
                    _stable_seed(fold_seed, classifier_name, "denoiser_aware", model_name),
                )
                train_seconds[f"{classifier_name}/aware/{model_name}"] = time.time() - started

        fold_results = {
            "status": "running",
            "train_subjects": list(map(str, train_subjects)),
            "test_subjects": list(map(str, test_subjects)) if isinstance(test_subjects, (list, tuple, np.ndarray)) else [str(test_subjects)],
            "split_metadata": _small_metadata(metadata),
            "validation": validation_manifest,
            "training_augmentation": train_aug_manifest,
            "validation_augmentation": val_aug_manifest,
            "denoiser_aware_training": aware_training_hashes,
            "training_seconds": train_seconds,
            "clean_sha256": _array_sha256(clean_test),
            "clean": {},
            "conditions": {},
        }
        if previous_fold:
            fold_results["conditions"] = previous_fold.get("conditions", {})
        results["folds"][fold_name] = fold_results
        _atomic_json_dump(results, result_path)
        for classifier_name in classifier_names:
            fold_results["clean"][classifier_name] = {
                "frozen_clean": _metrics(decoders["frozen_clean"][classifier_name], clean_test, y_test, device),
                "noise_augmented": _metrics(decoders["noise_augmented"][classifier_name], clean_test, y_test, device),
                "denoiser_aware": {
                    model: _metrics(decoders["denoiser_aware"][model][classifier_name], clean_test, y_test, device)
                    for model in denoiser_names
                },
            }

        for noise_type in noise_types:
            condition_seed = _stable_seed(fold_seed, "test", noise_type)
            injected = test_injector.inject_dB(
                X_test, noise_type, snr_db=[0.0], seed=condition_seed
            )
            for snr_db in snr_levels:
                key = f"{noise_type}_{snr_db:.1f}dB"
                noisy = injected["clean"] + injected["noise"] * 10.0 ** (-.05 * snr_db)
                noisy_hash = _array_sha256(noisy)
                condition = fold_results["conditions"].get(key, {
                    "noise_type": noise_type,
                    "snr_db": float(snr_db),
                    "corruption_seed": int(condition_seed),
                    "spatial_model": injected["spatial_model"],
                    "artifact_epoch_synthesis": injected["artifact_epoch_synthesis"],
                    "noisy_sha256": noisy_hash,
                    "noisy": {},
                    "denoisers": {},
                })
                if condition.get("noisy_sha256") != noisy_hash:
                    raise ValueError(
                        f"Determinism failure while resuming {fold_name}/{key}: "
                        "corruption hash changed"
                    )
                for classifier_name in classifier_names:
                    if classifier_name not in condition["noisy"]:
                        condition["noisy"][classifier_name] = {
                            "frozen_clean": _metrics(decoders["frozen_clean"][classifier_name], noisy, y_test, device),
                            "noise_augmented": _metrics(decoders["noise_augmented"][classifier_name], noisy, y_test, device),
                        }
                fold_results["conditions"][key] = condition
                _atomic_json_dump(results, result_path)
                for model_name in denoiser_names:
                    if model_name in condition["denoisers"]:
                        continue
                    denoised = denoise_overlap_add(
                        noisy, model_name, noise_type, task_name, False, device
                    )
                    from denoisers.inference import clear_cache
                    clear_cache()
                    entry = {
                        "denoised_sha256": _array_sha256(denoised),
                        "signal_metrics": compute_all_signal_metrics(
                            noisy, denoised, injected["clean"], sfreq=sfreq
                        ),
                        "classifiers": {},
                    }
                    for classifier_name in classifier_names:
                        entry["classifiers"][classifier_name] = {
                            "frozen_clean": _metrics(decoders["frozen_clean"][classifier_name], denoised, y_test, device),
                            "noise_augmented": _metrics(decoders["noise_augmented"][classifier_name], denoised, y_test, device),
                            "denoiser_aware": _metrics(decoders["denoiser_aware"][model_name][classifier_name], denoised, y_test, device),
                        }
                    condition["denoisers"][model_name] = entry
                    _atomic_json_dump(results, result_path)
                fold_results["conditions"][key] = condition

        fold_results["status"] = "complete"
        _atomic_json_dump(results, result_path)

    results["status"] = "complete"
    results["finished_at"] = datetime.now().isoformat()
    _atomic_json_dump(results, result_path)
    return results
