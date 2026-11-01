#!/usr/bin/env python3
"""Materialize fixed pretrained-denoiser outputs for prepared SEED v5 folds."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import compute_all_signal_metrics
from run_benchmark_v2 import DEFAULT_DENOISERS
from utils.denoising_windows import OLA_METADATA, denoise_overlap_add
from utils.prepared_cache_v4 import (
    atomic_json_dump,
    atomic_save_array,
    exclusive_lock,
    load_array,
    sha256_file,
    sha256_json,
)


PIPELINE_REVISION = "5.0_seed_emotion_subject_group_prepared_cache_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--denoisers", nargs="+", default=["all"])
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--task-name", default="seed_emotion", choices=["seed_emotion"])
    parser.add_argument("--trial-batch-size", type=int, default=32)
    parser.add_argument(
        "--min-available-memory-gib", type=float, default=30.0,
        help="Refuse a large denoiser build below this host-memory threshold",
    )
    parser.set_defaults(verify_hashes=True)
    parser.add_argument(
        "--skip-hash-verification", dest="verify_hashes", action="store_false",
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
            f"Denoiser preparation requires {minimum_gib:.1f} GiB available; "
            f"server currently has {available_gib:.1f} GiB"
        )


def _load_manifest(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _save_relative(root: Path, relative: Path, value: np.ndarray) -> Dict[str, Any]:
    record = atomic_save_array(value, root / relative)
    record["path"] = str(relative)
    return record


def _checkpoint_identity(model_name: str, noise_types: Sequence[str]) -> Dict[str, Any]:
    from denoisers.inference import _get_checkpoint_path

    checkpoints: Dict[str, List[Dict[str, str]]] = {}
    for noise_type in noise_types:
        value = _get_checkpoint_path(model_name, noise_type)
        paths = list(value) if isinstance(value, tuple) else [value]
        checkpoints[noise_type] = [
            {"path": str(path), "sha256": sha256_file(path)} for path in paths
        ]
    code_paths = [
        PROJECT_ROOT / "prepare_seed_emotion_denoised_v5.py",
        PROJECT_ROOT / "utils" / "denoising_windows.py",
        PROJECT_ROOT / "utils" / "noise_injector_v2.py",
        PROJECT_ROOT / "denoisers" / "inference.py",
        PROJECT_ROOT / "evaluation" / "metrics.py",
    ] + sorted((PROJECT_ROOT / "denoisers" / "models").glob("*.py"))
    return {
        "model": model_name,
        "checkpoints": checkpoints,
        "code_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
            for path in code_paths
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": __import__("torch").__version__,
            "cuda": __import__("torch").version.cuda,
            "cudnn": __import__("torch").backends.cudnn.version(),
        },
    }


def _denoise_selected(
    noisy: np.ndarray,
    assignment: np.ndarray,
    selected: np.ndarray,
    noise_types: Sequence[str],
    model_name: str,
    task_name: str,
    device: str,
    trial_batch_size: int,
) -> np.ndarray:
    noisy = np.asarray(noisy)
    assignment = np.asarray(assignment)
    selected = np.asarray(selected)
    if assignment.shape != (len(noisy),):
        raise ValueError("Artifact assignment length does not match noisy trials")
    if selected.ndim != 1 or len(np.unique(selected)) != len(selected):
        raise ValueError("Selected trial indices must be one-dimensional and unique")
    if len(selected) and (selected.min() < 0 or selected.max() >= len(noisy)):
        raise ValueError("Selected trial index is out of range")
    if not np.issubdtype(assignment.dtype, np.integer):
        raise TypeError("Artifact assignment must use an integer dtype")
    if np.any(assignment < 0) or np.any(assignment >= len(noise_types)):
        raise ValueError("Artifact assignment contains an unknown noise type")
    output = np.full(
        (len(selected), noisy.shape[1], noisy.shape[2]), dtype=np.float32,
        fill_value=np.nan,
    )
    output_position = {int(index): position for position, index in enumerate(selected)}
    for type_index, noise_type in enumerate(noise_types):
        trial_indices = selected[assignment[selected] == type_index]
        if not len(trial_indices):
            continue
        denoised = denoise_overlap_add(
            noisy[trial_indices], model_name, noise_type, task_name, False,
            device, trial_batch_size=trial_batch_size,
        )
        positions = [output_position[int(index)] for index in trial_indices]
        output[positions] = denoised
    if not np.isfinite(output).all():
        raise AssertionError("Denoising did not cover every selected trial")
    return output


def _build_aware_mix(
    clean: np.ndarray,
    noisy: np.ndarray,
    assignment: np.ndarray,
    variant_mask: np.ndarray,
    noise_types: Sequence[str],
    model_name: str,
    task_name: str,
    device: str,
    trial_batch_size: int,
) -> np.ndarray:
    selected = np.flatnonzero(variant_mask)
    denoised = _denoise_selected(
        noisy, assignment, selected, noise_types, model_name, task_name,
        device, trial_batch_size,
    )
    mixed = np.array(clean, dtype=np.float32, copy=True)
    mixed[selected] = denoised
    return mixed


def _build_model(
    cache_root: Path,
    fold_dir: Path,
    fold_manifest: Dict[str, Any],
    model_name: str,
    task_name: str,
    device: str,
    trial_batch_size: int,
    verify_hashes: bool,
) -> Dict[str, Any]:
    model_dir = fold_dir / "denoisers" / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = model_dir / "manifest.json"
    noise_types = fold_manifest["noise_types"]
    snr_levels = fold_manifest["snr_levels"]
    dependency = {
        "schema_version": 1,
        "pipeline_revision": PIPELINE_REVISION,
        "fold_content_sha256": fold_manifest["fold_content_sha256"],
        "checkpoint_identity": _checkpoint_identity(model_name, noise_types),
        "ola": OLA_METADATA,
        "trial_batch_size": int(trial_batch_size),
        "dtype": "float32",
        "input_sha256": {
            key: fold_manifest["arrays"][key]["sha256"]
            for key in (
                "fit_aug_clean", "fit_aug_noisy", "fit_noise_type_index",
                "fit_variant_mask", "validation_aug_clean",
                "validation_aug_noisy", "validation_noise_type_index",
                "validation_variant_mask", "test_clean", "test_labels",
            )
        },
        "test_residual_sha256": {
            noise: fold_manifest["test_corruptions"][noise]["base_residual"]["sha256"]
            for noise in noise_types
        },
    }
    dependency_sha256 = sha256_json(dependency)
    existing: Dict[str, Any] = {}
    if manifest_path.is_file():
        existing = _load_manifest(manifest_path)
        if existing.get("dependency_sha256") != dependency_sha256:
            raise ValueError(
                f"Denoised cache identity changed; use a new cache root: {model_dir}"
            )
        if existing.get("status") == "complete":
            if verify_hashes:
                for record in existing["arrays"].values():
                    load_array(model_dir, record, verify_hash=True)
                for noise_outputs in existing["test_outputs"].values():
                    for output in noise_outputs.values():
                        load_array(
                            model_dir, output["denoised"], verify_hash=True,
                        )
            return existing

    arrays = fold_manifest["arrays"]
    get = lambda name: load_array(
        fold_dir, arrays[name], verify_hash=verify_hashes,
    )
    records = existing.get("arrays", {})
    required_training = {
        "fit_denoiser_aware_mix", "validation_denoiser_aware_mix",
    }
    if not required_training.issubset(records):
        fit_mix = _build_aware_mix(
            get("fit_aug_clean"), get("fit_aug_noisy"),
            get("fit_noise_type_index"), get("fit_variant_mask"), noise_types,
            model_name, task_name, device, trial_batch_size,
        )
        validation_mix = _build_aware_mix(
            get("validation_aug_clean"), get("validation_aug_noisy"),
            get("validation_noise_type_index"),
            get("validation_variant_mask"), noise_types, model_name, task_name,
            device, trial_batch_size,
        )
        records = {
            "fit_denoiser_aware_mix": _save_relative(
                model_dir, Path("train") / "fit_mix.npy", fit_mix,
            ),
            "validation_denoiser_aware_mix": _save_relative(
                model_dir, Path("train") / "validation_mix.npy", validation_mix,
            ),
        }
        del fit_mix, validation_mix
        atomic_json_dump({
            "status": "building",
            "dependency": dependency,
            "dependency_sha256": dependency_sha256,
            "arrays": records,
            "test_outputs": existing.get("test_outputs", {}),
            "updated_at": datetime.now().isoformat(),
        }, manifest_path)
    else:
        for record in records.values():
            load_array(model_dir, record, verify_hash=verify_hashes)

    clean_test = get("test_clean")
    test_outputs: Dict[str, Any] = existing.get("test_outputs", {})
    for noise_type in noise_types:
        residual = load_array(
            fold_dir,
            fold_manifest["test_corruptions"][noise_type]["base_residual"],
            verify_hash=verify_hashes,
        )
        test_outputs.setdefault(noise_type, {})
        for snr_db in snr_levels:
            condition = f"{float(snr_db):.1f}dB"
            if condition in test_outputs[noise_type]:
                load_array(
                    model_dir,
                    test_outputs[noise_type][condition]["denoised"],
                    verify_hash=verify_hashes,
                )
                continue
            noisy = clean_test + residual * 10.0 ** (-.05 * float(snr_db))
            denoised = denoise_overlap_add(
                noisy, model_name, noise_type, task_name, False, device,
                trial_batch_size=trial_batch_size,
            )
            record = _save_relative(
                model_dir,
                Path("test") / noise_type / condition / "denoised.npy",
                denoised,
            )
            test_outputs[noise_type][condition] = {
                "denoised": record,
                "signal_metrics": compute_all_signal_metrics(
                    noisy, denoised, clean_test, sfreq=256.0,
                ),
            }
            del noisy, denoised
            manifest = {
                "status": "building",
                "dependency": dependency,
                "dependency_sha256": dependency_sha256,
                "arrays": records,
                "test_outputs": test_outputs,
                "updated_at": datetime.now().isoformat(),
            }
            atomic_json_dump(manifest, manifest_path)

    manifest = {
        "status": "complete",
        "dependency": dependency,
        "dependency_sha256": dependency_sha256,
        "arrays": records,
        "test_outputs": test_outputs,
        "completed_at": datetime.now().isoformat(),
    }
    manifest["content_sha256"] = sha256_json({
        "dependency_sha256": dependency_sha256,
        "arrays": records,
        "test_outputs": test_outputs,
    })
    atomic_json_dump(manifest, manifest_path)
    from denoisers.inference import clear_cache
    clear_cache()
    return manifest


def main() -> None:
    args = parse_args()
    _require_available_memory(args.min_available_memory_gib)
    fold_dir = args.cache_dir / "folds" / f"fold_{args.fold}"
    fold_manifest = _load_manifest(fold_dir / "manifest.json")
    if fold_manifest.get("status") != "data_complete":
        raise RuntimeError(f"Prepared fold is incomplete: {fold_dir}")
    if fold_manifest.get("task") != args.task_name:
        raise ValueError("Task name does not match the prepared fold")
    root_manifest = _load_manifest(args.cache_dir / "manifest.json")
    fold_key = f"fold_{args.fold}"
    registered = root_manifest.get("folds", {}).get(fold_key)
    if (
        root_manifest.get("identity", {}).get("task") != args.task_name
        or registered is None
        or registered.get("fold_content_sha256")
        != fold_manifest.get("fold_content_sha256")
    ):
        raise ValueError("Root-to-fold prepared cache linkage is invalid")
    from denoisers.inference import list_available_denoisers
    available = list_available_denoisers()
    models = DEFAULT_DENOISERS if args.denoisers == ["all"] else args.denoisers
    missing = [
        model for model in models
        if model not in available
        or any(noise not in available[model] for noise in fold_manifest["noise_types"])
    ]
    if missing:
        raise ValueError(f"Unavailable denoiser/checkpoint combinations: {missing}")
    device = f"cuda:{args.gpu}"
    for model_name in models:
        with exclusive_lock(
            fold_dir / "denoisers" / model_name / ".build.lock", wait=False,
        ):
            manifest = _build_model(
                args.cache_dir, fold_dir, fold_manifest, model_name,
                args.task_name, device, args.trial_batch_size,
                args.verify_hashes,
            )
        print(
            f"prepared fold={args.fold} denoiser={model_name} "
            f"status={manifest['status']}", flush=True,
        )


if __name__ == "__main__":
    main()
