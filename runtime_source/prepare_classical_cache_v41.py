#!/usr/bin/env python3
"""Materialize reference Wavelet and ASR outputs for immutable v4 MI folds."""
from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import compute_all_signal_metrics
from utils.prepared_cache_v4 import (
    atomic_json_dump,
    atomic_save_array,
    exclusive_lock,
    load_array,
    sha256_array,
    sha256_file,
    sha256_json,
)


INPUT_PIPELINE_REVISION = "4.0_validation_artifact_isolation_prepared_cache_v1"
CLASSICAL_CACHE_REVISION = "4.1_external_reference_baselines_v1"
BASELINES = ("WaveletBayes", "ASR")
WAVELET_PARAMETERS = {
    "wavelet": "db1",
    "method": "BayesShrink",
    "mode": "soft",
    "sigma": None,
    "wavelet_levels": None,
    "rescale_sigma": True,
    "channel_axis": None,
}
ASR_PARAMETERS = {
    "sfreq": 256,
    "cutoff": 5,
    "blocksize": 100,
    "win_len": 0.5,
    "win_overlap": 0.66,
    "max_bad_chans": 0.3,
    "max_dropout_fraction": 0.1,
    "min_clean_fraction": 0.25,
    "method": "euclid",
    "memory": None,
    "estimator": "scm",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--baselines", nargs="+", default=list(BASELINES))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--asr-calibration-seconds", type=float, default=60.0)
    parser.set_defaults(verify_hashes=True)
    parser.add_argument(
        "--skip-hash-verification", dest="verify_hashes", action="store_false",
    )
    return parser.parse_args()


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _save_relative(root: Path, relative: Path, value: np.ndarray) -> Dict[str, Any]:
    record = atomic_save_array(value, root / relative)
    record["path"] = str(relative)
    return record


def _module_version(name: str) -> str:
    module = __import__(name)
    return str(getattr(module, "__version__", "unknown"))


def _reference_identity(model_name: str) -> Dict[str, Any]:
    common = {
        "model": model_name,
        "classical_cache_revision": CLASSICAL_CACHE_REVISION,
        "code_sha256": {
            "prepare_classical_cache_v41.py": sha256_file(Path(__file__)),
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }
    if model_name == "WaveletBayes":
        return {
            **common,
            "implementation": "skimage.restoration.denoise_wavelet",
            "source_url": "https://github.com/scikit-image/scikit-image",
            "algorithm_backend": "https://github.com/PyWavelets/pywt",
            "versions": {
                "scikit_image": _module_version("skimage"),
                "PyWavelets": _module_version("pywt"),
            },
            "parameters": WAVELET_PARAMETERS,
            "application": "independent 1D transform per trial and EEG channel",
        }
    if model_name == "ASR":
        return {
            **common,
            "implementation": "meegkit.asr.ASR",
            "source_url": "https://github.com/nbara/python-meegkit",
            "upstream_reference": "https://github.com/sccn/clean_rawdata",
            "versions": {
                "meegkit": _module_version("meegkit"),
                "pyriemann": _module_version("pyriemann"),
            },
            "parameters": ASR_PARAMETERS,
            "application": (
                "fold-fit-clean calibration; fresh online state per subject"
            ),
        }
    raise ValueError(f"Unknown classical baseline: {model_name}")


def _subject_from_uid(uid: str) -> str:
    parts = str(uid).split(":")
    if len(parts) < 3 or not parts[2]:
        raise ValueError(f"Cannot recover subject identity from trial UID: {uid!r}")
    return parts[2]


def _round_robin_calibration_indices(
    trial_uid: np.ndarray,
    n_timepoints: int,
    sfreq: float,
    target_seconds: float,
) -> np.ndarray:
    if not np.isfinite(target_seconds) or target_seconds < 30.0:
        raise ValueError("ASR calibration must contain at least 30 seconds")
    requested = int(math.ceil(target_seconds * sfreq / n_timepoints))
    buckets: Dict[str, List[int]] = {}
    for index, uid in enumerate(trial_uid):
        buckets.setdefault(_subject_from_uid(uid), []).append(index)
    selected: List[int] = []
    offset = 0
    subjects = sorted(buckets)
    while len(selected) < requested:
        progressed = False
        for subject in subjects:
            if offset < len(buckets[subject]):
                selected.append(buckets[subject][offset])
                progressed = True
                if len(selected) == requested:
                    break
        if not progressed:
            break
        offset += 1
    if len(selected) < requested:
        raise ValueError("Insufficient fold-training EEG for ASR calibration")
    return np.asarray(selected, dtype=np.int64)


def _wavelet_transform(X: np.ndarray, workers: int) -> np.ndarray:
    from joblib import Parallel, delayed
    from skimage.restoration import denoise_wavelet

    value = np.asarray(X)
    flat = value.reshape(-1, value.shape[-1])

    def transform(signal: np.ndarray) -> np.ndarray:
        return np.asarray(
            denoise_wavelet(signal, **WAVELET_PARAMETERS), dtype=np.float32,
        )[: signal.shape[-1]]

    transformed = Parallel(n_jobs=workers, prefer="threads")(
        delayed(transform)(signal) for signal in flat
    )
    output = np.asarray(transformed, dtype=np.float32).reshape(value.shape)
    if output.shape != value.shape or not np.isfinite(output).all():
        raise ValueError("Wavelet output failed shape/finite-value contract")
    return output


def _fit_asr(clean_fit: np.ndarray, calibration_indices: np.ndarray):
    from meegkit.asr import ASR

    selected = np.asarray(clean_fit[calibration_indices], dtype=np.float64)
    calibration = selected.transpose(1, 0, 2).reshape(selected.shape[1], -1)
    model = ASR(**ASR_PARAMETERS)
    model.fit(calibration)
    if not getattr(model, "_fitted", False):
        raise RuntimeError("MEEGkit ASR did not enter fitted state")
    return model


def _asr_transform(
    X: np.ndarray, fitted_model, trial_uid: np.ndarray | None = None,
) -> np.ndarray:
    value = np.asarray(X, dtype=np.float64)
    if trial_uid is None:
        model = copy.deepcopy(fitted_model)
        output = model.transform(value)
    else:
        if len(value) != len(trial_uid):
            raise ValueError("ASR trial UID length mismatch")
        subjects = np.asarray([_subject_from_uid(uid) for uid in trial_uid])
        output = np.empty_like(value)
        for subject in sorted(set(subjects.tolist())):
            selected = np.flatnonzero(subjects == subject)
            model = copy.deepcopy(fitted_model)
            output[selected] = model.transform(value[selected])
    output = np.asarray(output, dtype=np.float32)
    if output.shape != X.shape or not np.isfinite(output).all():
        raise ValueError("ASR output failed shape/finite-value contract")
    return output


def _selected_transform(
    noisy: np.ndarray,
    selected: np.ndarray,
    transform: Callable[[np.ndarray, np.ndarray], np.ndarray],
    trial_uid: np.ndarray,
) -> np.ndarray:
    selected = np.asarray(selected, dtype=np.int64)
    if selected.ndim != 1 or len(np.unique(selected)) != len(selected):
        raise ValueError("Selected trial indices must be one-dimensional and unique")
    if len(selected) and (selected.min() < 0 or selected.max() >= len(noisy)):
        raise ValueError("Selected trial index is out of range")
    return transform(np.asarray(noisy[selected]), np.asarray(trial_uid[selected]))


def _aware_mix(
    clean: np.ndarray,
    noisy: np.ndarray,
    variant_mask: np.ndarray,
    transform: Callable[[np.ndarray, np.ndarray], np.ndarray],
    trial_uid: np.ndarray,
) -> np.ndarray:
    selected = np.flatnonzero(variant_mask)
    mixed = np.array(clean, dtype=np.float32, copy=True)
    mixed[selected] = _selected_transform(
        noisy, selected, transform, trial_uid,
    )
    if not np.isfinite(mixed).all():
        raise ValueError("Classical denoiser-aware mixture contains non-finite values")
    return mixed


def _build_baseline(
    fold_dir: Path,
    fold_manifest: Mapping[str, Any],
    model_name: str,
    workers: int,
    calibration_seconds: float,
    verify_hashes: bool,
) -> Dict[str, Any]:
    model_dir = fold_dir / "denoisers" / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = model_dir / "manifest.json"
    arrays = fold_manifest["arrays"]
    get = lambda name: load_array(
        fold_dir, arrays[name], verify_hash=verify_hashes,
    )
    clean_fit = get("fit_clean")
    fit_uid = get("fit_trial_uid")
    calibration_indices = None
    calibration_identity: Dict[str, Any] = {"required": False}
    if model_name == "ASR":
        calibration_indices = _round_robin_calibration_indices(
            fit_uid, clean_fit.shape[-1], 256.0, calibration_seconds,
        )
        calibration_identity = {
            "required": True,
            "partition": "fit_clean_only",
            "target_seconds": float(calibration_seconds),
            "actual_seconds": float(
                len(calibration_indices) * clean_fit.shape[-1] / 256.0
            ),
            "indices_sha256": sha256_array(calibration_indices),
            "selected_trial_uid_sha256": sha256_array(
                np.asarray(fit_uid[calibration_indices])
            ),
            "n_trials": int(len(calibration_indices)),
            "n_subjects": int(len({
                _subject_from_uid(uid) for uid in fit_uid[calibration_indices]
            })),
        }
    dependency = {
        "schema_version": 1,
        "pipeline_revision": INPUT_PIPELINE_REVISION,
        "classical_cache_revision": CLASSICAL_CACHE_REVISION,
        "fold_content_sha256": fold_manifest["fold_content_sha256"],
        "checkpoint_identity": _reference_identity(model_name),
        "calibration": calibration_identity,
        "dtype": "float32",
        "input_sha256": {
            key: arrays[key]["sha256"]
            for key in (
                "fit_clean", "fit_aug_clean", "fit_aug_noisy",
                "fit_variant_mask", "fit_trial_uid", "validation_aug_clean",
                "validation_aug_noisy", "validation_variant_mask",
                "validation_trial_uid",
                "test_clean", "test_labels", "test_trial_uid",
            )
        },
        "test_residual_sha256": {
            noise: fold_manifest["test_corruptions"][noise]["base_residual"]["sha256"]
            for noise in fold_manifest["noise_types"]
        },
    }
    dependency_sha256 = sha256_json(dependency)
    existing: Dict[str, Any] = {}
    if manifest_path.is_file():
        existing = _read_json(manifest_path)
        if existing.get("dependency_sha256") != dependency_sha256:
            raise ValueError(
                f"Classical cache identity changed; use a new cache root: {model_dir}"
            )
        if existing.get("status") == "complete":
            if verify_hashes:
                for record in existing["arrays"].values():
                    load_array(model_dir, record, verify_hash=True)
                for by_snr in existing["test_outputs"].values():
                    for output in by_snr.values():
                        load_array(model_dir, output["denoised"], verify_hash=True)
            return existing

    if model_name == "WaveletBayes":
        transform = lambda value, uid: _wavelet_transform(value, workers)
    else:
        fitted_asr = _fit_asr(clean_fit, calibration_indices)
        transform = lambda value, uid: _asr_transform(value, fitted_asr, uid)

    records = existing.get("arrays", {})
    required = {"fit_denoiser_aware_mix", "validation_denoiser_aware_mix"}
    if not required.issubset(records):
        fit_mix = _aware_mix(
            get("fit_aug_clean"), get("fit_aug_noisy"),
            get("fit_variant_mask"), transform, fit_uid,
        )
        validation_mix = _aware_mix(
            get("validation_aug_clean"), get("validation_aug_noisy"),
            get("validation_variant_mask"), transform,
            get("validation_trial_uid"),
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

    clean_test = get("test_clean")
    test_outputs: Dict[str, Any] = existing.get("test_outputs", {})
    for noise_type in fold_manifest["noise_types"]:
        residual = load_array(
            fold_dir,
            fold_manifest["test_corruptions"][noise_type]["base_residual"],
            verify_hash=verify_hashes,
        )
        test_outputs.setdefault(noise_type, {})
        for snr_db in fold_manifest["snr_levels"]:
            condition = f"{float(snr_db):.1f}dB"
            if condition in test_outputs[noise_type]:
                load_array(
                    model_dir, test_outputs[noise_type][condition]["denoised"],
                    verify_hash=verify_hashes,
                )
                continue
            noisy = clean_test + residual * 10.0 ** (-0.05 * float(snr_db))
            denoised = transform(noisy, get("test_trial_uid"))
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
            atomic_json_dump({
                "status": "building",
                "dependency": dependency,
                "dependency_sha256": dependency_sha256,
                "arrays": records,
                "test_outputs": test_outputs,
                "updated_at": datetime.now().isoformat(),
            }, manifest_path)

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
    return manifest


def main() -> None:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    unknown = sorted(set(args.baselines) - set(BASELINES))
    if unknown:
        raise ValueError(f"Unknown classical baselines: {unknown}")
    fold_dir = args.cache_dir / "folds" / f"fold_{args.fold}"
    fold_manifest = _read_json(fold_dir / "manifest.json")
    if (
        fold_manifest.get("status") != "data_complete"
        or fold_manifest.get("pipeline_revision") != INPUT_PIPELINE_REVISION
    ):
        raise ValueError("Prepared fold is incomplete or uses another protocol")
    root_manifest = _read_json(args.cache_dir / "manifest.json")
    registered = root_manifest.get("folds", {}).get(f"fold_{args.fold}")
    if (
        root_manifest.get("identity", {}).get("task") != fold_manifest.get("task")
        or registered is None
        or registered.get("fold_content_sha256")
        != fold_manifest.get("fold_content_sha256")
    ):
        raise ValueError("Root-to-fold prepared cache linkage is invalid")
    for model_name in args.baselines:
        with exclusive_lock(
            fold_dir / "denoisers" / model_name / ".build.lock", wait=False,
        ):
            manifest = _build_baseline(
                fold_dir, fold_manifest, model_name, args.workers,
                args.asr_calibration_seconds, args.verify_hashes,
            )
        print(
            f"classical_cache fold={args.fold} baseline={model_name} "
            f"status={manifest['status']}", flush=True,
        )


if __name__ == "__main__":
    main()
