#!/usr/bin/env python3
"""Prepare immutable SEED emotion inputs before any classifier training.

Stage 1 materializes one canonical, UID-addressed subject at a time.  Later
stages add frozen folds, corruptions and denoiser outputs without rereading the
raw MATLAB files.  This file is deliberately separate from v3 so the running
legacy queue remains byte-for-byte untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from protocols.experiment_v2 import _stable_seed
from run_benchmark_v2 import DEFAULT_NOISE_TYPES
from tasks.seed_emotion.loader import SeedEmotionLoader
from utils.noise_injector_v2 import _apply_filter, _design_bandpass
from utils.prepared_cache_v4 import (
    SCHEMA_VERSION,
    atomic_json_dump,
    atomic_save_array,
    exclusive_lock,
    joint_record_hash,
    load_array,
    sha256_array,
    sha256_file,
    sha256_json,
    stratified_indices,
)
from utils.provenance_noise_v4 import ProvenanceNoiseInjector


PIPELINE_REVISION = "5.0_seed_emotion_subject_group_prepared_cache_v1"
SUBJECT_CACHE_REVISION = "seed_emotion_raw_window_cache_v1"
TASK_NAME = "seed_emotion"
TARGET_SFREQ = 256
_VERIFIED_SUBJECTS = set()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[TASK_NAME], default=TASK_NAME)
    parser.add_argument(
        "--stage", choices=["subjects", "folds", "verify"], default="subjects",
    )
    parser.add_argument("--subjects", nargs="+", help="Optional subject ids")
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-windows", type=int, default=16000)
    parser.add_argument("--max-test-windows", type=int, default=8000)
    parser.add_argument("--noise-types", nargs="+", default=DEFAULT_NOISE_TYPES)
    parser.add_argument(
        "--snr", nargs="+", type=float, default=[-5.0, 0.0],
        help="Initial scoped benchmark conditions (default: -5 and 0 dB)",
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.set_defaults(verify_hashes=True)
    parser.add_argument(
        "--skip-hash-verification", dest="verify_hashes", action="store_false",
        help="Diagnostic only; formal preparation verifies every parent cache",
    )
    parser.add_argument("--wait-for-lock", action="store_true")
    parser.add_argument(
        "--min-available-memory-gib", type=float,
        help="Fold-stage admission threshold (default: 40 GiB)",
    )
    return parser.parse_args()


def _require_available_memory(minimum_gib: float) -> None:
    meminfo = Path("/proc/meminfo")
    if minimum_gib <= 0 or not meminfo.is_file():
        return
    fields = {}
    for line in meminfo.read_text(encoding="ascii").splitlines():
        key, value = line.split(":", 1)
        fields[key] = int(value.strip().split()[0])
    available_gib = fields["MemAvailable"] / 1024.0 ** 2
    if available_gib < minimum_gib:
        raise RuntimeError(
            f"Fold preparation requires {minimum_gib:.1f} GiB available; "
            f"server currently has {available_gib:.1f} GiB"
        )


def _loader(task: str):
    if task != TASK_NAME:
        raise ValueError(f"Unsupported task: {task}")
    return SeedEmotionLoader()


def _subjects(task: str, loader) -> List[str]:
    if task != TASK_NAME:
        raise ValueError(f"Unsupported task: {task}")
    return loader.list_subjects()


def _code_identity() -> Dict[str, str]:
    candidates = [
        PROJECT_ROOT / "utils" / "noise_injector_v2.py",
        PROJECT_ROOT / "utils" / "resample.py",
        PROJECT_ROOT / "tasks" / "seed_emotion" / "loader.py",
    ]
    return {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in candidates if path.is_file()
    }


def _root_identity(task: str, loader) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "pipeline_revision": PIPELINE_REVISION,
        "subject_cache_revision": SUBJECT_CACHE_REVISION,
        "task": task,
        "target_sfreq_hz": TARGET_SFREQ,
        "dtype": "float32",
        "channel_names": list(loader.channel_names),
        "n_channels": 62,
        "n_timepoints": 1024,
        "preprocessing": {
            "source_unit": "microvolt",
            "stored_unit": "volt",
            "unit_scale": 1e-6,
            "resampling": "scipy.signal.resample_poly",
            "native_sfreq_hz": 200,
            "window_samples": 1024,
            "window_seconds": 4.0,
            "window_stride_samples": 1024,
            "discard_first_source_sample": True,
            "bandpass_hz": [1.0, 45.0],
            "bandpass_order": 3,
        },
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "code_sha256": _code_identity(),
    }


def _openbmi_subject(loader, subject: str):
    arrays, labels, uids, sources = [], [], [], []
    subject_number = loader._subject_number(subject)
    for session in (1, 2):
        source = loader._file_path(subject, session)
        X_native, y = loader._load_session(subject, session)
        X = resample_poly(
            X_native.astype(np.float64, copy=False), up=32, down=125, axis=-1,
        ).astype(np.float32)
        arrays.append(X)
        labels.append(y.astype(np.int64, copy=False))
        uids.extend(
            "openbmi-mi:v1:{subject}:session{session}:offline_train:trial{trial:03d}".format(
                subject=subject, session=session, trial=trial,
            )
            for trial in range(len(y))
        )
        sources.append({
            "session": session,
            "subject_number": subject_number,
            "relative_path": str(source.relative_to(loader.data_dir)),
            "sha256": sha256_file(source),
            "n_trials": int(len(y)),
        })
    return (
        np.concatenate(arrays), np.concatenate(labels),
        np.asarray(uids, dtype="<U96"), sources,
    )


def _bcic_subject(loader, subject: str):
    arrays, labels, uids, sources = [], [], [], []
    for session_arg, source_name in (("train", "training"), ("eval", "evaluation")):
        source = loader.data_dir / subject / f"{source_name}.mat"
        X, y = loader.load_subject_256hz_trials(subject, session=session_arg)
        arrays.append(X.astype(np.float32, copy=False))
        labels.append(y.astype(np.int64, copy=False))
        uids.extend(
            "bcic2a:v1:{subject}:{session}:trial{trial:03d}".format(
                subject=subject, session=source_name, trial=trial,
            )
            for trial in range(len(y))
        )
        sources.append({
            "session": source_name,
            "relative_path": str(source.relative_to(loader.data_dir)),
            "sha256": sha256_file(source),
            "n_trials": int(len(y)),
        })
    return (
        np.concatenate(arrays), np.concatenate(labels),
        np.asarray(uids, dtype="<U96"), sources,
    )


def _load_raw_subject(task: str, loader, subject: str):
    if task != TASK_NAME:
        raise ValueError(f"Unsupported task: {task}")
    X, y, uid, sources = loader.load_subject_256hz_windows(subject)
    for entry in sources:
        entry["sha256"] = sha256_file(loader.data_dir / entry["relative_path"])
    return X, y, uid, sources


def _verify_subject(
    subject_dir: Path, expected_subject: str, verify_hashes: bool,
) -> Dict[str, Any]:
    manifest_path = subject_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing subject manifest: {manifest_path}")
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("status") != "complete":
        raise ValueError(f"Incomplete subject cache: {subject_dir}")
    if manifest.get("subject") != expected_subject:
        raise ValueError(f"Subject identity mismatch: {subject_dir}")
    arrays = {
        name: load_array(subject_dir, record, verify_hash=verify_hashes)
        for name, record in manifest["arrays"].items()
    }
    n_trials = len(arrays["labels"])
    if arrays["resampled"].shape[0] != n_trials or arrays["clean"].shape[0] != n_trials:
        raise ValueError(f"Subject array length mismatch: {subject_dir}")
    if len(arrays["trial_uid"]) != n_trials:
        raise ValueError(f"Subject UID length mismatch: {subject_dir}")
    if len(set(arrays["trial_uid"].tolist())) != n_trials:
        raise ValueError(f"Duplicate trial UID within {expected_subject}")
    contract = joint_record_hash(
        manifest["arrays"], ("resampled", "clean", "labels", "trial_uid"),
    )
    if contract != manifest["joint_contract_sha256"]:
        raise ValueError(f"Subject joint contract mismatch: {subject_dir}")
    return manifest


def _subject_arrays(cache_root: Path, subject: str) -> Dict[str, np.ndarray]:
    subject_dir = cache_root / "subjects" / subject
    with open(subject_dir / "manifest.json", encoding="utf-8") as handle:
        manifest = json.load(handle)
    verify = subject not in _VERIFIED_SUBJECTS
    arrays = {
        name: load_array(subject_dir, record, verify_hash=verify)
        for name, record in manifest["arrays"].items()
    }
    if verify:
        _VERIFIED_SUBJECTS.add(subject)
    return arrays


def _fold_code_identity() -> Dict[str, str]:
    paths = [
        PROJECT_ROOT / "prepare_seed_emotion_cache_v5.py",
        PROJECT_ROOT / "tasks" / "seed_emotion" / "loader.py",
        PROJECT_ROOT / "utils" / "provenance_noise_v4.py",
        PROJECT_ROOT / "utils" / "noise_injector_v2.py",
        PROJECT_ROOT / "protocols" / "experiment_v2.py",
        PROJECT_ROOT / "run_benchmark_v2.py",
    ]
    return {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in paths
    }


def _verify_array_record_tree(root: Path, value: Any) -> None:
    if isinstance(value, dict):
        if {"path", "shape", "dtype", "sha256", "nbytes"}.issubset(value):
            load_array(root, value, verify_hash=True)
            return
        for child in value.values():
            _verify_array_record_tree(root, child)
    elif isinstance(value, list):
        for child in value:
            _verify_array_record_tree(root, child)


def _fold_plans(task: str, subjects: Sequence[str], seed: int) -> List[Dict[str, Any]]:
    if task != TASK_NAME:
        raise ValueError(f"Unsupported task: {task}")
    ordered = list(subjects)
    shuffled = np.asarray(ordered, dtype=object)[
        np.random.RandomState(seed).permutation(len(ordered))
    ]
    test_groups = [group.tolist() for group in np.array_split(shuffled, 5)]
    plans = []
    for fold_index, test_subjects in enumerate(test_groups):
        test_set = set(test_subjects)
        outer_train = [subject for subject in ordered if subject not in test_set]
        fold_name = f"fold_{fold_index}"
        fold_seed = _stable_seed(seed, task, fold_name)
        validation_position = int(fold_seed % len(outer_train))
        validation_subjects = [outer_train[validation_position]]
        validation_set = set(validation_subjects)
        fit_subjects = [subject for subject in outer_train if subject not in validation_set]
        plans.append({
            "fold_index": fold_index,
            "fold_name": fold_name,
            "fold_seed": int(fold_seed),
            "fit_subjects": fit_subjects,
            "validation_subjects": validation_subjects,
            "test_subjects": test_subjects,
        })
    return plans


def _gather_role(
    cache_root: Path,
    subjects: Sequence[str],
    maximum: Optional[int],
    seed: int,
) -> Dict[str, np.ndarray]:
    cached = [(subject, _subject_arrays(cache_root, subject)) for subject in subjects]
    labels = np.concatenate([arrays["labels"] for _, arrays in cached])
    uids = np.concatenate([arrays["trial_uid"] for _, arrays in cached])
    selected = stratified_indices(labels, maximum, seed)
    boundaries = np.cumsum([0] + [len(arrays["labels"]) for _, arrays in cached])
    output: Dict[str, List[np.ndarray]] = {"resampled": [], "clean": []}
    for subject_index, (_, arrays) in enumerate(cached):
        start, end = boundaries[subject_index:subject_index + 2]
        local = selected[(selected >= start) & (selected < end)] - start
        if len(local):
            output["resampled"].append(np.asarray(arrays["resampled"][local]))
            output["clean"].append(np.asarray(arrays["clean"][local]))
    gathered = {
        "resampled": np.concatenate(output["resampled"]),
        "clean": np.concatenate(output["clean"]),
        "labels": labels[selected].astype(np.int64, copy=False),
        "trial_uid": uids[selected],
        "selected_index": selected,
    }
    if len(set(gathered["trial_uid"].tolist())) != len(gathered["trial_uid"]):
        raise ValueError("Duplicate trial UID after fold gathering")
    return gathered


def _partition_epoch_hashes(injector, noise_type: str) -> set:
    return {
        hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
        for row in injector._noise_cache[noise_type]
    }


def _artifact_inputs(
    cache_root: Path,
    channel_names: Sequence[str],
    noise_types: Sequence[str],
) -> Tuple[Dict[str, ProvenanceNoiseInjector], Dict[str, Any]]:
    injectors = {
        role: ProvenanceNoiseInjector(
            sfreq=TARGET_SFREQ, seed=42, artifact_partition=role,
            channel_names=list(channel_names),
        )
        for role in ("train", "validation", "test")
    }
    artifact_root = cache_root / "artifact_partitions"
    artifact_root.mkdir(parents=True, exist_ok=True)
    identity: Dict[str, Any] = {"roles": {}, "noise_types": list(noise_types)}
    for noise_type in noise_types:
        if any(noise_type not in injector.available_noise_types for injector in injectors.values()):
            raise ValueError(f"Missing artifact source for {noise_type}")
        role_sets = {
            role: set(injector._artifact_indices[noise_type].tolist())
            for role, injector in injectors.items()
        }
        if role_sets["train"] & role_sets["validation"] or role_sets["train"] & role_sets["test"] or role_sets["validation"] & role_sets["test"]:
            raise AssertionError(f"Artifact index leakage for {noise_type}")
        content_sets = {
            role: _partition_epoch_hashes(injector, noise_type)
            for role, injector in injectors.items()
        }
        if content_sets["train"] & content_sets["validation"] or content_sets["train"] & content_sets["test"] or content_sets["validation"] & content_sets["test"]:
            raise AssertionError(f"Exact duplicate artifact content crosses roles for {noise_type}")
        source_path = injectors["train"].noise_dir / f"{noise_type}_all_epochs.npy"
        if noise_type == "motion":
            source_path = injectors["train"].noise_dir / "motion_all_epochs.npy"
        per_noise = {
            "source_path": str(source_path),
            "source_sha256": sha256_file(source_path),
            "roles": {},
        }
        for role, injector in injectors.items():
            relative = Path(noise_type) / f"{role}_source_index.npy"
            record = atomic_save_array(
                injector._artifact_indices[noise_type], artifact_root / relative,
            )
            record["path"] = str(relative)
            per_noise["roles"][role] = record
        identity["roles"][noise_type] = per_noise
    identity["sha256"] = sha256_json(identity)
    atomic_json_dump(identity, artifact_root / "manifest.json")
    return injectors, identity


def _save_relative(root: Path, relative: Path, array: np.ndarray) -> Dict[str, Any]:
    record = atomic_save_array(array, root / relative)
    record["path"] = str(relative)
    return record


def _save_sampling_provenance(
    fold_dir: Path,
    prefix: Path,
    injector: ProvenanceNoiseInjector,
    noise_type: str,
) -> Dict[str, Any]:
    source_index = injector.last_sampling_provenance[
        "artifact_source_index"
    ]
    used = set(source_index[source_index >= 0].tolist())
    allowed = set(injector._artifact_indices[noise_type].tolist())
    if not used.issubset(allowed):
        raise AssertionError(
            f"Artifact provenance escapes {injector.artifact_partition} "
            f"partition for {noise_type}"
        )
    return {
        name: _save_relative(fold_dir, prefix / f"{name}.npy", value)
        for name, value in injector.last_sampling_provenance.items()
    }


def _balanced_corruption(
    raw: np.ndarray,
    noise_types: Sequence[str],
    snr_levels: Sequence[float],
    injector: ProvenanceNoiseInjector,
    seed: int,
    fold_dir: Path,
    role: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    rng = np.random.RandomState(seed)
    assignment = np.tile(
        np.arange(len(noise_types), dtype=np.int16),
        int(np.ceil(len(raw) / len(noise_types))),
    )
    rng.shuffle(assignment)
    assignment = assignment[:len(raw)]
    selected_snr = rng.choice(np.asarray(snr_levels, dtype=np.float64), size=len(raw))
    clean = np.empty_like(raw, dtype=np.float32)
    noisy = np.empty_like(raw, dtype=np.float32)
    manifests = {}
    for type_index, noise_type in enumerate(noise_types):
        indices = np.flatnonzero(assignment == type_index)
        if not len(indices):
            raise ValueError(
                f"Role {role} has fewer trials than configured noise types"
            )
        result = injector.inject_dB(
            raw[indices], noise_type, snr_db=[0.0],
            seed=_stable_seed(seed, noise_type),
        )
        clean[indices] = result["clean"]
        scale = 10.0 ** (-.05 * selected_snr[indices])
        noisy[indices] = result["clean"] + result["noise"] * scale[:, None, None]
        manifests[noise_type] = {
            "n_trials": int(len(indices)),
            "trial_indices_sha256": sha256_array(indices),
            "spatial_model": result["spatial_model"],
            "spatial_mixing_sha256": result["spatial_mixing_sha256"],
            "sampling": _save_sampling_provenance(
                fold_dir, Path("provenance") / role / noise_type, injector,
                noise_type,
            ),
        }
    return clean, noisy, assignment, selected_snr, manifests


def _variant_mask(length: int, seed: int) -> np.ndarray:
    mask = np.zeros(length, dtype=np.bool_)
    permutation = np.random.RandomState(seed).permutation(length)
    mask[permutation[:length // 2]] = True
    return mask


def _build_fold(
    task: str,
    plan: Dict[str, Any],
    cache_root: Path,
    injectors: Dict[str, ProvenanceNoiseInjector],
    artifact_identity: Dict[str, Any],
    noise_types: Sequence[str],
    snr_levels: Sequence[float],
    max_train: int,
    max_test: int,
    verify_hashes: bool,
) -> Dict[str, Any]:
    fold_dir = cache_root / "folds" / plan["fold_name"]
    manifest_path = fold_dir / "manifest.json"
    aug_seed = _stable_seed(int(plan["fold_seed"]), "augmentation")
    identity_payload = {
        "schema_version": SCHEMA_VERSION,
        "pipeline_revision": PIPELINE_REVISION,
        "task": task,
        "plan": plan,
        "noise_types": list(noise_types),
        "snr_levels": [float(value) for value in snr_levels],
        "max_train_windows": max_train,
        "max_test_windows": max_test,
        "artifact_identity_sha256": artifact_identity["sha256"],
        "augmentation_seed": int(aug_seed),
        "fold_code_sha256": _fold_code_identity(),
    }
    expected_identity = sha256_json(identity_payload)
    if manifest_path.is_file():
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        if (
            manifest.get("status") == "data_complete"
            and manifest.get("configuration_sha256") == expected_identity
        ):
            if verify_hashes:
                _verify_array_record_tree(fold_dir, manifest["arrays"])
                _verify_array_record_tree(
                    fold_dir, manifest["fit_augmentation"],
                )
                _verify_array_record_tree(
                    fold_dir, manifest["validation_augmentation"],
                )
                _verify_array_record_tree(
                    fold_dir, manifest["test_corruptions"],
                )
            return manifest
        raise ValueError(
            f"Fold cache identity changed or is incomplete; use a new cache "
            f"root instead of overwriting {fold_dir}"
        )
    fold_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(fold_dir / ".build.lock", wait=False):
        fold_seed = int(plan["fold_seed"])
        fit = _gather_role(
            cache_root, plan["fit_subjects"], max_train, fold_seed,
        )
        validation_cap = None if max_train is None else max(64, max_train // 5)
        validation = _gather_role(
            cache_root, plan["validation_subjects"], validation_cap, fold_seed + 1,
        )
        test = _gather_role(
            cache_root, plan["test_subjects"], max_test, fold_seed + 2,
        )
        fit_uids = set(fit["trial_uid"].tolist())
        validation_uids = set(validation["trial_uid"].tolist())
        test_uids = set(test["trial_uid"].tolist())
        if fit_uids & validation_uids or fit_uids & test_uids or validation_uids & test_uids:
            raise AssertionError(f"Trial UID leakage in {plan['fold_name']}")

        arrays: Dict[str, Dict[str, Any]] = {}
        for role, payload in (("fit", fit), ("validation", validation), ("test", test)):
            for name in ("clean", "labels", "trial_uid", "selected_index"):
                key = f"{role}_{name}"
                arrays[key] = _save_relative(
                    fold_dir, Path("arrays") / f"{key}.npy", payload[name],
                )

        fit_aug_clean, fit_aug_noisy, fit_assignment, fit_snr, fit_aug_manifest = _balanced_corruption(
            fit["resampled"], noise_types, snr_levels, injectors["train"],
            aug_seed, fold_dir, "fit",
        )
        val_aug_clean, val_aug_noisy, val_assignment, val_snr, val_aug_manifest = _balanced_corruption(
            validation["resampled"], noise_types, snr_levels,
            injectors["validation"], aug_seed + 1, fold_dir, "validation",
        )
        if not np.array_equal(fit_aug_clean, fit["clean"]):
            raise AssertionError("Fit clean differs between cached and injection paths")
        if not np.array_equal(val_aug_clean, validation["clean"]):
            raise AssertionError(
                "Validation clean differs between cached and injection paths"
            )
        fit_mask = _variant_mask(len(fit_aug_clean), aug_seed + 2)
        val_mask = _variant_mask(len(val_aug_clean), aug_seed + 3)
        noise_aug_fit = fit_aug_clean.copy()
        noise_aug_fit[fit_mask] = fit_aug_noisy[fit_mask]
        noise_aug_val = val_aug_clean.copy()
        noise_aug_val[val_mask] = val_aug_noisy[val_mask]
        augmentation_arrays = {
            "fit_aug_clean": fit_aug_clean,
            "fit_aug_noisy": fit_aug_noisy,
            "fit_noise_type_index": fit_assignment,
            "fit_snr_db": fit_snr,
            "fit_variant_mask": fit_mask,
            "fit_noise_augmented_mix": noise_aug_fit,
            "validation_aug_clean": val_aug_clean,
            "validation_aug_noisy": val_aug_noisy,
            "validation_noise_type_index": val_assignment,
            "validation_snr_db": val_snr,
            "validation_variant_mask": val_mask,
            "validation_noise_augmented_mix": noise_aug_val,
        }
        for name, value in augmentation_arrays.items():
            arrays[name] = _save_relative(
                fold_dir, Path("arrays") / f"{name}.npy", value,
            )

        test_corruptions = {}
        for noise_type in noise_types:
            condition_seed = _stable_seed(fold_seed, "test", noise_type)
            result = injectors["test"].inject_dB(
                test["resampled"], noise_type, snr_db=[0.0], seed=condition_seed,
            )
            if not np.array_equal(result["clean"], test["clean"]):
                raise AssertionError(
                    f"Cached clean differs from injected clean for {noise_type}"
                )
            residual_record = _save_relative(
                fold_dir, Path("test_residuals") / f"{noise_type}_0db.npy",
                result["noise"],
            )
            test_corruptions[noise_type] = {
                "seed": int(condition_seed),
                "base_residual": residual_record,
                "spatial_model": result["spatial_model"],
                "spatial_mixing_sha256": result["spatial_mixing_sha256"],
                "artifact_epoch_synthesis": result["artifact_epoch_synthesis"],
                "sampling": _save_sampling_provenance(
                    fold_dir, Path("provenance") / "test" / noise_type,
                    injectors["test"], noise_type,
                ),
            }

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "pipeline_revision": PIPELINE_REVISION,
            "status": "data_complete",
            "task": task,
            "protocol_changes_from_v3": [
                "validation_augmentation_uses_validation_artifact_partition",
                "window_uid_and_artifact_assignment_are_materialized",
                "outer_test_split_is_subject_grouped_and_session_is_never_split",
                "four_second_task_windows_use_internal_512_point_denoiser_ola",
                "prepared_cache_is_required_and_read_only",
            ],
            "direct_metric_comparison_to_v3": False,
            "created_at": datetime.now().isoformat(),
            "plan": plan,
            "noise_types": list(noise_types),
            "snr_levels": [float(value) for value in snr_levels],
            "max_train_windows": max_train,
            "max_test_windows": max_test,
            "artifact_identity_sha256": artifact_identity["sha256"],
            "augmentation_seed": int(aug_seed),
            "arrays": arrays,
            "fit_augmentation": fit_aug_manifest,
            "validation_augmentation": val_aug_manifest,
            "test_corruptions": test_corruptions,
        }
        manifest["configuration_sha256"] = expected_identity
        manifest["fold_content_sha256"] = sha256_json({
            "configuration_sha256": expected_identity,
            "subject_contracts": {
                subject: _verify_subject(
                    cache_root / "subjects" / subject, subject, False,
                )["joint_contract_sha256"]
                for subject in (
                    plan["fit_subjects"]
                    + plan["validation_subjects"]
                    + plan["test_subjects"]
                )
            },
            "arrays": arrays,
            "fit_augmentation": fit_aug_manifest,
            "validation_augmentation": val_aug_manifest,
            "test_corruptions": test_corruptions,
        })
        atomic_json_dump(manifest, manifest_path)
        return manifest


def _build_subject(
    task: str, loader, subject: str, cache_root: Path, verify_hashes: bool,
) -> Dict[str, Any]:
    subject_dir = cache_root / "subjects" / subject
    manifest_path = subject_dir / "manifest.json"
    if manifest_path.is_file():
        return _verify_subject(subject_dir, subject, verify_hashes)

    subject_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(subject_dir / ".build.lock", wait=False):
        if manifest_path.is_file():
            return _verify_subject(subject_dir, subject, verify_hashes)
        X, y, uid, sources = _load_raw_subject(task, loader, subject)
        if X.dtype != np.float32 or y.dtype != np.int64:
            raise TypeError(f"Unexpected subject dtype for {subject}")
        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite resampled EEG for {subject}")
        if not (len(X) == len(y) == len(uid)):
            raise ValueError(f"Subject contract length mismatch for {subject}")
        bandpass = _design_bandpass(1.0, 45.0, TARGET_SFREQ, order=3)
        clean = _apply_filter(X, bandpass).astype(np.float32, copy=False)
        arrays = {
            "resampled": X,
            "clean": clean,
            "labels": y,
            "trial_uid": uid,
        }
        records = {
            name: atomic_save_array(value, subject_dir / f"{name}.npy")
            for name, value in arrays.items()
        }
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "pipeline_revision": PIPELINE_REVISION,
            "status": "complete",
            "task": task,
            "subject": subject,
            "created_at": datetime.now().isoformat(),
            "sources": sources,
            "arrays": records,
            "joint_contract_sha256": joint_record_hash(
                records, ("resampled", "clean", "labels", "trial_uid"),
            ),
        }
        atomic_json_dump(manifest, manifest_path)
        return manifest


def _load_or_create_root(cache_root: Path, identity: Dict[str, Any]) -> Dict[str, Any]:
    path = cache_root / "manifest.json"
    identity_hash = sha256_json(identity)
    if path.is_file():
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("identity_sha256") != identity_hash:
            raise ValueError(
                "Prepared cache identity changed; use a new --cache-dir instead "
                "of mixing protocol versions"
            )
        return manifest
    cache_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "building",
        "created_at": datetime.now().isoformat(),
        "identity": identity,
        "identity_sha256": identity_hash,
        "subjects": {},
    }
    atomic_json_dump(manifest, path)
    return manifest


def main() -> None:
    args = parse_args()
    if not args.noise_types or len(set(args.noise_types)) != len(args.noise_types):
        raise ValueError("--noise-types must be non-empty and unique")
    if (
        not args.snr
        or len(set(map(float, args.snr))) != len(args.snr)
        or not np.isfinite(np.asarray(args.snr, dtype=np.float64)).all()
    ):
        raise ValueError("--snr must contain unique finite values")
    loader = _loader(args.task)
    all_subjects = _subjects(args.task, loader)
    selected = all_subjects if args.subjects is None else args.subjects
    unknown = sorted(set(selected) - set(all_subjects))
    if unknown:
        raise ValueError(f"Unknown subjects for {args.task}: {unknown}")
    cache_root = args.cache_dir or (
        PROJECT_ROOT / "prepared_cache_v5" / args.task / "cache_v1"
    )
    identity = _root_identity(args.task, loader)
    with exclusive_lock(cache_root / ".root.lock", wait=args.wait_for_lock):
        root_manifest = _load_or_create_root(cache_root, identity)
        if args.stage in ("subjects", "verify"):
            for subject in selected:
                if args.stage == "verify":
                    subject_manifest = _verify_subject(
                        cache_root / "subjects" / subject, subject,
                        args.verify_hashes,
                    )
                else:
                    subject_manifest = _build_subject(
                        args.task, loader, subject, cache_root,
                        args.verify_hashes,
                    )
                root_manifest["subjects"][subject] = {
                    "manifest": f"subjects/{subject}/manifest.json",
                    "joint_contract_sha256": subject_manifest[
                        "joint_contract_sha256"
                    ],
                }
                atomic_json_dump(root_manifest, cache_root / "manifest.json")
                print(f"prepared subject={subject} cache={cache_root}", flush=True)
            if set(root_manifest["subjects"]) == set(all_subjects):
                root_manifest["status"] = "subjects_complete"
                root_manifest["subjects_completed_at"] = datetime.now().isoformat()
                atomic_json_dump(root_manifest, cache_root / "manifest.json")
        else:
            _require_available_memory(
                40.0 if args.min_available_memory_gib is None
                else args.min_available_memory_gib
            )
            if set(root_manifest.get("subjects", {})) != set(all_subjects):
                raise RuntimeError(
                    "All canonical subjects must be prepared before fold data"
                )
            plans = _fold_plans(args.task, all_subjects, args.seed)
            requested_folds = (
                list(range(len(plans))) if args.folds is None
                else sorted(set(args.folds))
            )
            invalid = [fold for fold in requested_folds if fold < 0 or fold >= len(plans)]
            if invalid:
                raise ValueError(f"Invalid fold indices: {invalid}")
            injectors, artifact_identity = _artifact_inputs(
                cache_root, loader.channel_names, args.noise_types,
            )
            root_manifest.setdefault("folds", {})
            for fold_index in requested_folds:
                fold_manifest = _build_fold(
                    args.task, plans[fold_index], cache_root, injectors,
                    artifact_identity, args.noise_types, args.snr,
                    args.max_train_windows, args.max_test_windows,
                    args.verify_hashes,
                )
                root_manifest["folds"][plans[fold_index]["fold_name"]] = {
                    "manifest": (
                        f"folds/{plans[fold_index]['fold_name']}/manifest.json"
                    ),
                    "configuration_sha256": fold_manifest[
                        "configuration_sha256"
                    ],
                    "fold_content_sha256": fold_manifest[
                        "fold_content_sha256"
                    ],
                }
                atomic_json_dump(root_manifest, cache_root / "manifest.json")
                print(
                    f"prepared fold={fold_index} cache={cache_root}", flush=True,
                )
            if len(root_manifest["folds"]) == len(plans):
                root_manifest["status"] = "fold_data_complete"
                root_manifest["folds_completed_at"] = datetime.now().isoformat()
                atomic_json_dump(root_manifest, cache_root / "manifest.json")
    print(f"cache_status={root_manifest['status']} cache_root={cache_root}")


if __name__ == "__main__":
    main()
