#!/usr/bin/env python3
"""Isolated causal-gate probe for task-oriented sleep EEG denoising.

This sidecar intentionally does not modify the v1 runner, queue, or manifests.
It rebuilds a new, internally coherent signal contract:

    source_100 -> 256 Hz -> injected clean_common + scaled residual = noisy
    clean_common/noisy -> explicit identity OLA -> 100 Hz
    oracle = clean_common (the exact known residual-removal target)
    denoised = real denoiser(noisy) -> 100 Hz
    denoised_clean = real denoiser(clean_common) -> 100 Hz (negative control)

The v1 injector filters its clean reference before computing the residual.  The
v2 probe preserves that filtered reference rather than adding the residual back
to the unfiltered source array.  GPU work is opt-in through --run-gpu.  Both
--dry-run and --verify-only are CPU-only and never instantiate CUDA models.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import platform
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import scipy
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import run_sleep_artifact_eval as R  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    compute_all_signal_metrics,
    compute_snr,
    compute_task_metrics,
)
from utils.denoising_windows import (  # noqa: E402
    OLA_METADATA,
    _crossfade_weight,
    _window_starts,
    denoise_overlap_add,
)
from utils.noise_injector_v2 import NoiseInjectorV2  # noqa: E402
from utils.prepared_cache_v4 import (  # noqa: E402
    atomic_json_dump,
    sha256_array,
    sha256_file,
    sha256_json,
)

PIPELINE_REVISION = "sleep_causal_v2_probe_20260915_prediction_taskgate"
SCHEMA_VERSION = 3
DEFAULT_SOURCE_ROOT = Path("results_sleep_artifact_eval_v1")
DEFAULT_SAVE_ROOT = Path("results_sleep_causal_v2_probe_20260915_prediction_taskgate")
DEFAULT_DENOISER = "EEGDnet"
DEFAULT_CLASSIFIER = "DeepSleepNet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", choices=list(R.DATASETS), required=True)
    parser.add_argument("--paradigm", choices=list(R.PARADIGMS), required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--source-save-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--save-root", type=Path, default=DEFAULT_SAVE_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=R._DEFAULT_CACHE)
    parser.add_argument("--classifiers", nargs="+", choices=list(R.CLASSIFIERS),
                        default=[DEFAULT_CLASSIFIER])
    parser.add_argument("--denoisers", nargs="+", choices=list(R.DENOISERS),
                        default=[DEFAULT_DENOISER])
    parser.add_argument("--noise-types", nargs="+", choices=list(R.NOISE_TYPES),
                        default=["EOG"])
    parser.add_argument("--snr-levels", nargs="+", type=float, default=[0.0])
    parser.add_argument(
        "--gpu", default="0",
        help="CUDA index (for example 0) or explicit torch device (for example cuda:0)",
    )
    parser.add_argument("--denoise-batch-size", type=int, default=None)
    parser.add_argument("--cpu-threads", type=int, default=2)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true",
                       help="validate source/checkpoint provenance only; no data or output")
    modes.add_argument("--verify-only", action="store_true",
                       help="CPU-only signal reconstruction gates; writes only a v2 sidecar")
    modes.add_argument("--run-gpu", action="store_true",
                       help="explicitly evaluate frozen checkpoint(s) and real denoiser(s)")
    return parser.parse_args()


def _cuda_device(gpu: str) -> str:
    """Normalize the documented CUDA index/device forms without double-prefixing."""
    value = str(gpu).strip()
    if value.isdigit():
        return f"cuda:{value}"
    if value.startswith("cuda:") and value[5:].isdigit():
        return value
    raise ValueError("--gpu must be a CUDA index such as 0 or a device such as cuda:0")


def _absolute(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _source_dir(args: argparse.Namespace) -> Path:
    return _absolute(args.source_save_root) / args.dataset / args.paradigm / args.split


def _result_dir(args: argparse.Namespace) -> Path:
    return _absolute(args.save_root) / args.dataset / args.paradigm / args.split


def _checkpoint_path(source_dir: Path, classifier: str) -> Path:
    return source_dir / "classifier_checkpoints" / "frozen_clean" / "none" / classifier / "classifier.pkl"


def _hold_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        handle.close()
        raise RuntimeError(f"v2 sidecar already running: {path}") from error
    return handle


def _source_and_checkpoints(
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], Path, Path, Dict[str, Dict[str, Any]]]:
    source_dir = _source_dir(args)
    manifest_path = source_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no v1 source manifest: {manifest_path}")
    source = _read_json(manifest_path)
    if source.get("status") != "complete":
        raise RuntimeError(f"source status={source.get('status')!r}, expected complete")
    if (source.get("dataset"), source.get("paradigm"), source.get("split")) != (
        args.dataset, args.paradigm, args.split
    ):
        raise RuntimeError("source manifest identity disagrees with CLI")
    config = source.get("run_config")
    required = ("max_fit_epochs", "max_val_epochs", "max_test_epochs",
                "denoise_batch_size")
    missing = [key for key in required if key not in (config or {})]
    if missing:
        raise RuntimeError(f"source run_config is missing {missing}")

    checkpoints: Dict[str, Dict[str, Any]] = {}
    for classifier in args.classifiers:
        training_key = f"frozen_clean/none/{classifier}"
        record = source.get("training", {}).get(training_key)
        if not isinstance(record, dict):
            raise RuntimeError(f"source lacks training record {training_key}")
        expected = record.get("checkpoint", {}).get("sha256")
        path = _checkpoint_path(source_dir, classifier)
        if not path.is_file():
            raise FileNotFoundError(f"missing frozen checkpoint: {path}")
        actual = sha256_file(path)
        if expected is None or actual != expected:
            raise RuntimeError(
                f"checkpoint SHA256 gate failed for {classifier}: "
                f"{actual} != {expected}"
            )
        checkpoints[classifier] = {
            "training_key": training_key,
            "path": str(path),
            "sha256": actual,
            "size_bytes": int(path.stat().st_size),
            "source_training": record,
        }
    return source, source_dir, manifest_path, checkpoints


def _split_args(source: Dict[str, Any], args: argparse.Namespace) -> argparse.Namespace:
    config = source["run_config"]
    return argparse.Namespace(
        dataset=args.dataset,
        paradigm=args.paradigm,
        split=args.split,
        cache_dir=_absolute(args.cache_dir),
        max_fit_epochs=config["max_fit_epochs"],
        max_val_epochs=config["max_val_epochs"],
        max_test_epochs=config["max_test_epochs"],
        verify_cache_hashes=False,
    )


def _identity_overlap_add(values: np.ndarray, window_size: int = 512,
                          hop_size: int = 256) -> np.ndarray:
    """Explicit identity OLA with v1's exact window geometry and weights.

    This is deliberately not a denoiser API hook.  It proves that window cutting,
    overlap weighting, and reconstruction themselves preserve each input.
    """
    values = np.ascontiguousarray(values, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError(f"identity OLA expects [trial, channel, time], got {values.shape}")
    original_points = values.shape[-1]
    if original_points < window_size:
        padded = np.pad(values, ((0, 0), (0, 0), (0, window_size - original_points)),
                        mode="reflect")
    else:
        padded = values
    n_points = padded.shape[-1]
    output = np.zeros_like(padded, dtype=np.float32)
    weight_sum = np.zeros((1, 1, n_points), dtype=np.float32)
    for start in _window_starts(n_points, window_size, hop_size):
        end = start + window_size
        weight = _crossfade_weight(
            start, end, n_points, window_size, hop_size
        )[None, None, :]
        output[..., start:end] += padded[..., start:end] * weight
        weight_sum[..., start:end] += weight
    if np.any(weight_sum <= 0):
        raise AssertionError("identity OLA left uncovered samples")
    return np.ascontiguousarray((output / weight_sum)[..., :original_points],
                                dtype=np.float32)


def _comparison(reference: np.ndarray, observed: np.ndarray,
                tolerance: float | None = None) -> Dict[str, Any]:
    if reference.shape != observed.shape or reference.dtype != observed.dtype:
        return {
            "passed": False,
            "shape_reference": list(reference.shape),
            "shape_observed": list(observed.shape),
            "dtype_reference": str(reference.dtype),
            "dtype_observed": str(observed.dtype),
        }
    difference = np.asarray(observed - reference, dtype=np.float32)
    max_abs = float(np.max(np.abs(difference)))
    rms = float(np.sqrt(np.mean(np.square(difference, dtype=np.float64))))
    scale = max(1.0, float(np.max(np.abs(reference))))
    allowed = float(tolerance if tolerance is not None else 2e-5 * scale)
    return {
        "passed": bool(np.isfinite(max_abs) and max_abs <= allowed),
        "max_abs": max_abs,
        "rms": rms,
        "tolerance": allowed,
        "reference_sha256": sha256_array(np.ascontiguousarray(reference)),
        "observed_sha256": sha256_array(np.ascontiguousarray(observed)),
    }


def _arm_record(values_256: np.ndarray) -> Dict[str, Any]:
    values_256 = np.ascontiguousarray(values_256, dtype=np.float32)
    if values_256.ndim != 3 or values_256.shape[1] != 1:
        raise ValueError(f"unexpected v2 arm geometry: {values_256.shape}")
    if not np.all(np.isfinite(values_256)):
        raise FloatingPointError("non-finite v2 arm")
    values_100 = np.ascontiguousarray(R._to100(values_256[:, 0, :]), dtype=np.float32)
    if values_100.ndim != 2 or values_100.shape[-1] != R.DEC_POINTS:
        raise AssertionError(f"unexpected decoder geometry {values_100.shape}")
    return {
        "shape_256": [int(v) for v in values_256.shape],
        "sha256_256": sha256_array(values_256),
        "shape_100": [int(v) for v in values_100.shape],
        "sha256_100": sha256_array(values_100),
    }


def _condition_key(noise_type: str, snr_db: float) -> str:
    return f"{noise_type}_{float(snr_db):.1f}dB"


def _code_identity() -> Dict[str, Any]:
    return {
        "probe": sha256_file(Path(__file__).resolve()),
        "v1_helpers": R._code_identity(),
    }


def _run_config(args: argparse.Namespace, source_manifest_sha: str) -> Dict[str, Any]:
    return {
        "classifiers": list(args.classifiers),
        "denoisers": list(args.denoisers),
        "noise_types": list(args.noise_types),
        "snr_levels": [float(v) for v in args.snr_levels],
        "denoise_batch_size": args.denoise_batch_size,
        "source_manifest_sha256": source_manifest_sha,
        "base_residual_seed_namespace": "sleep_causal_v2",
        "injection_contract": "filtered_clean_common_plus_scaled_residual",
    }


def _initial_manifest(
    args: argparse.Namespace,
    source: Dict[str, Any],
    source_manifest_path: Path,
    checkpoints: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    config = _run_config(args, sha256_file(source_manifest_path))
    identity = {
        "schema_version": SCHEMA_VERSION,
        "pipeline_revision": PIPELINE_REVISION,
        "dataset": args.dataset,
        "paradigm": args.paradigm,
        "split": args.split,
        "source_manifest": str(source_manifest_path),
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "source_identity_sha256": source.get("identity_sha256"),
        "source_run_config": source.get("run_config"),
        "frozen_checkpoints": checkpoints,
        "config": config,
        "config_sha256": sha256_json(config),
        "code_sha256": _code_identity(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
        },
        "denoising_window": OLA_METADATA,
        "clean_preprocessing": {
            "owner": "NoiseInjectorV2._preprocess_eeg",
            "method": "zero_phase_sos_bandpass",
            "band_hz": [1.0, 45.0],
            "order": 3,
            "sfreq": float(R.RT_SFREQ),
        },
        "single_bipolar_policy": {
            "kind": "single_bipolar_scalar",
            "claim": "one recorded bipolar derivation; no scalp-topography claim",
        },
    }
    return {
        **identity,
        "identity_sha256": sha256_json(identity),
        "status": "initializing",
        "execution_status": "initializing",
        "scientific_status": "not_evaluated",
        "started_at": datetime.now().isoformat(),
        "conditions": {},
    }


def _resume_or_create(
    result_dir: Path,
    fresh: Dict[str, Any],
) -> Tuple[Dict[str, Any], Path]:
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / "manifest.json"
    if not path.is_file():
        return fresh, path
    old = _read_json(path)
    if old.get("identity_sha256") != fresh["identity_sha256"]:
        raise RuntimeError(
            f"existing v2 sidecar has different identity: {path}; choose another --save-root"
        )
    if old.get("execution_status") in {"complete", "verified"}:
        raise RuntimeError(f"refusing to overwrite terminal v2 sidecar: {path}")
    return old, path


def _assert_y_true(source_dir: Path, y_test: np.ndarray) -> Dict[str, Any]:
    path = source_dir / "y_true.npy"
    if not path.is_file():
        raise FileNotFoundError(f"source y_true gate missing: {path}")
    stored = np.load(path)
    passed = bool(np.array_equal(stored, y_test))
    if not passed:
        raise RuntimeError("reloaded y_test differs from v1 source y_true.npy")
    return {"path": str(path), "sha256": sha256_file(path), "passed": True,
            "n_epochs": int(len(y_test))}


def _build_condition(
    source_256: np.ndarray,
    injected: Dict[str, Any],
    noise_type: str,
    snr_db: float,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    clean_common = np.ascontiguousarray(injected["clean"], dtype=np.float32)
    base_residual = np.ascontiguousarray(injected["noise"], dtype=np.float32)
    scale = float(10.0 ** (-0.05 * float(snr_db)))
    residual = np.ascontiguousarray(base_residual * np.float32(scale), dtype=np.float32)
    noisy = np.ascontiguousarray(np.add(clean_common, residual, dtype=np.float32))
    recomposed = np.ascontiguousarray(np.add(clean_common, residual, dtype=np.float32))

    identity_clean = _identity_overlap_add(clean_common)
    identity_noisy = _identity_overlap_add(noisy)

    # Materialize the oracle as the actual float32 residual subtraction.  It is
    # intentionally separate from clean_common so the evaluated oracle follows
    # the stated operation rather than a clean-reference shortcut.
    oracle = np.ascontiguousarray(
        np.subtract(noisy, residual, dtype=np.float32)
    )

    common_100 = np.ascontiguousarray(R._to100(clean_common[:, 0, :]), dtype=np.float32)
    noisy_100 = np.ascontiguousarray(R._to100(noisy[:, 0, :]), dtype=np.float32)
    nominal = float(snr_db)
    realized_256 = float(compute_snr(clean_common, residual))
    realized_100 = float(compute_snr(common_100, noisy_100 - common_100))

    decomposition_exact = bool(
        np.array_equal(noisy, recomposed)
        and sha256_array(noisy) == sha256_array(recomposed)
    )
    oracle_comparison = _comparison(clean_common, oracle)
    gates = {
        "noisy_decomposition": {
            "passed": decomposition_exact,
            "noisy_sha256": sha256_array(noisy),
            "recomposed_sha256": sha256_array(recomposed),
        },
        "oracle_residual_subtraction": {
            "definition": "float32(noisy - scaled_residual)",
            "passed": oracle_comparison["passed"],
            "oracle_sha256": sha256_array(oracle),
            "clean_common_sha256": sha256_array(clean_common),
            "comparison_to_clean_common": oracle_comparison,
        },
        "identity_ola_clean": _comparison(clean_common, identity_clean),
        "identity_ola_noisy": _comparison(noisy, identity_noisy),
        "realized_snr": {
            "nominal_db": nominal,
            "actual_256_db": realized_256,
            "actual_100_db": realized_100,
            "actual_256_nominal_error_db": float(realized_256 - nominal),
            "passed": bool(abs(realized_256 - nominal) <= 1e-3),
        },
    }
    gates["passed"] = bool(
        gates["noisy_decomposition"]["passed"]
        and gates["oracle_residual_subtraction"]["passed"]
        and gates["identity_ola_clean"]["passed"]
        and gates["identity_ola_noisy"]["passed"]
        and gates["realized_snr"]["passed"]
    )
    if not gates["passed"]:
        raise RuntimeError(f"v2 causal gate failed for {_condition_key(noise_type, snr_db)}")

    arms = {
        "source_clean_roundtrip": _arm_record(source_256),
        "clean_common": _arm_record(clean_common),
        "noisy": _arm_record(noisy),
        "identity_ola_clean": _arm_record(identity_clean),
        "identity_ola_noisy": _arm_record(identity_noisy),
        "oracle": _arm_record(oracle),
    }
    provenance = {
        "channel": {
            "kind": "single_bipolar_scalar",
            "derivation": None,
            "n_channels": 1,
            "topographic_claim": "none",
            "injector_reported_spatial_model": injected.get("spatial_model"),
            "injector_spatial_mixing_sha256": injected.get("spatial_mixing_sha256"),
        },
        "artifact_partition": injected.get("artifact_partition"),
        "artifact_epoch_synthesis": injected.get("artifact_epoch_synthesis"),
        "base_residual_sha256_256": sha256_array(base_residual),
        "scaled_residual_sha256_256": sha256_array(residual),
        "clean_common_sha256_256": sha256_array(clean_common),
        "source_clean_sha256_256": sha256_array(source_256),
        "scale": scale,
    }
    record = {
        "noise_type": noise_type,
        "snr_db": float(snr_db),
        "provenance": provenance,
        "gates": gates,
        "arms": arms,
        "signal_metrics": {
            "identity_ola_noisy": compute_all_signal_metrics(
                noisy, identity_noisy, clean_common, sfreq=R.RT_SFREQ
            ),
            "oracle": compute_all_signal_metrics(
                noisy, oracle, clean_common, sfreq=R.RT_SFREQ
            ),
        },
    }
    arrays = {
        "source_clean_roundtrip": source_256,
        "clean_common": clean_common,
        "noisy": noisy,
        "identity_ola_clean": identity_clean,
        "identity_ola_noisy": identity_noisy,
        "oracle": oracle,
    }
    return record, arrays


def _metric_max_abs_difference(expected: Dict[str, Any],
                               observed: Dict[str, Any]) -> float:
    values: List[float] = []
    for key, expected_value in expected.items():
        observed_value = observed.get(key)
        if expected_value is None or observed_value is None:
            continue
        if isinstance(expected_value, (int, float)) and isinstance(observed_value, (int, float)):
            values.append(abs(float(expected_value) - float(observed_value)))
    return max(values) if values else 0.0


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    """Write a compressed prediction artifact without exposing a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _prediction_diagnostic(y_true: np.ndarray, prediction: np.ndarray,
                           logits: np.ndarray, probability: np.ndarray) -> Dict[str, Any]:
    y_true = np.ascontiguousarray(y_true, dtype=np.int64)
    prediction = np.ascontiguousarray(prediction, dtype=np.int64)
    logits = np.ascontiguousarray(logits, dtype=np.float32)
    probability = np.ascontiguousarray(probability, dtype=np.float32)
    if probability.ndim != 2 or probability.shape[0] != len(y_true):
        raise ValueError(f"invalid probability shape {probability.shape} for {len(y_true)} labels")
    if prediction.shape != y_true.shape:
        raise ValueError(f"prediction shape {prediction.shape} != y_true shape {y_true.shape}")
    if logits.shape != probability.shape:
        raise ValueError(f"logits shape {logits.shape} != probability shape {probability.shape}")
    if not np.all(np.isfinite(logits)):
        raise FloatingPointError("non-finite classifier logits/posterior-log-probabilities")
    if not np.all(np.isfinite(probability)):
        raise FloatingPointError("non-finite classifier probabilities")
    n_classes = probability.shape[1]
    if np.any(probability < 0.0) or np.any(probability > 1.0):
        raise RuntimeError("saved classifier probabilities fall outside [0, 1]")
    if not np.allclose(probability.sum(axis=1), 1.0, rtol=0.0, atol=1e-5):
        raise RuntimeError("saved classifier probabilities do not sum to one per epoch")
    if np.any(y_true < 0) or np.any(y_true >= n_classes):
        raise RuntimeError("y_true contains a class outside the saved posterior support")
    if np.any(prediction < 0) or np.any(prediction >= n_classes):
        raise RuntimeError("prediction contains a class outside the saved posterior support")
    argmax = np.argmax(probability, axis=1).astype(np.int64)
    if not np.array_equal(argmax, prediction):
        raise RuntimeError("classifier prediction is not the argmax of saved probabilities")
    observed = np.unique(y_true)
    predicted = np.unique(prediction)
    observed_counts = {str(int(label)): int(np.sum(y_true == label)) for label in observed}
    prediction_counts = {str(int(label)): int(np.sum(prediction == label)) for label in predicted}
    return {
        "n_epochs": int(len(y_true)),
        "y_true_sha256": sha256_array(y_true),
        "hard_prediction_sha256": sha256_array(prediction),
        "logits_sha256": sha256_array(logits),
        "probability_sha256": sha256_array(probability),
        "observed_class_counts": observed_counts,
        "predicted_class_counts": prediction_counts,
        "all_observed_classes_predicted": bool(
            all(int(np.sum(prediction == label)) > 0 for label in observed)
        ),
        "probabilities_finite": True,
        "logits_finite": True,
        "argmax_matches_prediction": True,
    }


def _save_prediction_artifact(
    result_dir: Path,
    condition: str,
    arm: str,
    denoiser: str,
    classifier: str,
    y_true: np.ndarray,
    prediction: np.ndarray,
    logits: np.ndarray,
    probability: np.ndarray,
    record_ids: np.ndarray,
    logit_kind: str,
) -> Dict[str, Any]:
    """Persist exactly the classifier outputs used for task metrics.

    DeepSleepNet exposes probabilities after averaging window-level softmaxes,
    rather than one final native pre-softmax vector.  Its `logits` array is
    therefore explicitly marked as posterior log-probability; AttnSleep stores
    its actual model pre-softmax output in the same field.
    """
    y_true = np.ascontiguousarray(y_true, dtype=np.int64)
    prediction = np.ascontiguousarray(prediction, dtype=np.int64)
    logits = np.ascontiguousarray(logits, dtype=np.float32)
    probability = np.ascontiguousarray(probability, dtype=np.float32)
    record_ids = np.ascontiguousarray(record_ids, dtype=np.int64)
    if record_ids.shape != y_true.shape:
        raise ValueError("record_ids must align one-for-one with y_true")
    diagnostic = _prediction_diagnostic(y_true, prediction, logits, probability)
    posterior_log_probability = np.ascontiguousarray(
        np.log(np.clip(probability, np.float32(1e-12), np.float32(1.0))),
        dtype=np.float32,
    )
    filename = f"{arm}__{denoiser or 'none'}__{classifier}.npz"
    path = result_dir / "predictions" / condition / filename
    _atomic_npz(
        path,
        y_true=y_true,
        prediction=prediction,
        logits=logits,
        probability=probability,
        posterior_log_probability=posterior_log_probability,
        record_id=record_ids,
    )
    return {
        **diagnostic,
        "path": str(path.relative_to(result_dir)),
        "file_sha256": sha256_file(path),
        "record_id_sha256": sha256_array(record_ids),
        "posterior_log_probability_sha256": sha256_array(posterior_log_probability),
        "native_logits_available": bool(logit_kind == "model_pre_softmax"),
        "logit_kind": logit_kind,
        "posterior_log_probability_kind": (
            "log(probability used for prediction); not a native pre-softmax logit"
        ),
    }


def _assert_prediction_input(values_100: np.ndarray, expected_sha256: str,
                             arm: str) -> str:
    actual = sha256_array(np.ascontiguousarray(values_100, dtype=np.float32))
    if actual != expected_sha256:
        raise RuntimeError(
            f"classifier input SHA mismatch for {arm}: {actual} != {expected_sha256}"
        )
    return actual


def _predict_with_artifact(
    checkpoint: Any,
    classifier: str,
    values_100: np.ndarray,
    y_true: np.ndarray,
    record_ids: np.ndarray,
    device: str,
    result_dir: Path,
    condition: str,
    arm: str,
    denoiser: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """One inference pass, then save the same outputs used for all metrics."""
    R._to_device(checkpoint, device)
    try:
        if classifier == "AttnSleep":
            logits = np.ascontiguousarray(
                checkpoint._predict_logits(values_100), dtype=np.float32
            )
            probability = np.exp(logits - logits.max(axis=1, keepdims=True))
            probability /= probability.sum(axis=1, keepdims=True)
            logit_kind = "model_pre_softmax"
        else:
            probability = R._predict_proba(checkpoint, classifier, values_100, record_ids)
            probability = np.ascontiguousarray(probability, dtype=np.float32)
            logits = np.ascontiguousarray(
                np.log(np.clip(probability, np.float32(1e-12), np.float32(1.0))),
                dtype=np.float32,
            )
            logit_kind = "posterior_log_probability_after_window_softmax_mean"
    finally:
        R._to_device(checkpoint, "cpu")
        torch.cuda.empty_cache()
    probability = np.ascontiguousarray(probability, dtype=np.float32)
    prediction = np.argmax(probability, axis=1).astype(np.int64)
    metrics = compute_task_metrics(y_true, prediction, probability)
    artifact = _save_prediction_artifact(
        result_dir, condition, arm, denoiser, classifier,
        y_true, prediction, logits, probability, record_ids, logit_kind,
    )
    return metrics, artifact


def _build_task_recovery_gate(record: Dict[str, Any], args: argparse.Namespace) -> None:
    """Keep execution success separate from per-classifier recovery attribution."""
    reference_arm = "identity_ola_clean"
    raw_arm = "identity_ola_noisy"
    base_diagnostics = record["prediction_diagnostics"]["arms"]
    cells: List[Dict[str, Any]] = []
    gate: Dict[str, Any] = {
        "reference_clean_arm": reference_arm,
        "matched_raw_arm": raw_arm,
        "signal_gates_passed": bool(record["gates"].get("passed", False)),
        "classifiers": {},
    }
    for classifier in args.classifiers:
        clean_metric = record["task_metrics"][reference_arm][classifier]
        raw_metric = record["task_metrics"][raw_arm][classifier]
        clean_diag = base_diagnostics[reference_arm][classifier]
        raw_diag = base_diagnostics[raw_arm][classifier]
        replay_passed = bool(
            record["gates"]["frozen_clean_checkpoint_replay"][classifier]["passed"]
        )
        by_denoiser: Dict[str, Any] = {}
        for denoiser in args.denoisers:
            den_record = record["denoisers"][denoiser]
            clean_control_metric = den_record["denoised_clean"]["task_metrics"][classifier]
            den_metric = den_record["task_metrics"][classifier]
            clean_control_diag = den_record["denoised_clean"]["prediction_diagnostics"][classifier]
            den_diag = den_record["prediction_diagnostics"][classifier]
            raw_loss = float(clean_metric["macro_f1"] - raw_metric["macro_f1"])
            recovery = float(den_metric["macro_f1"] - raw_metric["macro_f1"])
            comparison_eligible = bool(
                gate["signal_gates_passed"] and replay_passed
                and clean_diag["all_observed_classes_predicted"] and raw_loss > 0.0
                and clean_control_diag["hard_prediction_sha256"]
                == clean_diag["hard_prediction_sha256"]
            )
            cell = {
                "denoised_clean_arm": "denoised_clean",
                "denoised_arm": "denoised",
                "checkpoint_replay_passed": replay_passed,
                "reference_clean_has_full_prediction_support": clean_diag["all_observed_classes_predicted"],
                "raw_noisy_prediction_support": raw_diag["all_observed_classes_predicted"],
                "denoised_prediction_support": den_diag["all_observed_classes_predicted"],
                "raw_noisy_loss_macro_f1": raw_loss,
                "raw_noisy_loss_observed": bool(raw_loss > 0.0),
                "denoised_minus_raw_macro_f1": recovery,
                "denoised_clean_delta_macro_f1": float(
                    clean_control_metric["macro_f1"] - clean_metric["macro_f1"]
                ),
                "denoised_clean_hard_predictions_changed": (
                    clean_control_diag["hard_prediction_sha256"]
                    != clean_diag["hard_prediction_sha256"]
                ),
                "comparison_eligible_for_unadjusted_recovery": comparison_eligible,
                "recovery_observed": bool(recovery > 0.0),
                "unadjusted_recovery_attributable": bool(
                    comparison_eligible and recovery > 0.0
                ),
            }
            by_denoiser[denoiser] = cell
            cells.append(cell)
        gate["classifiers"][classifier] = {"denoisers": by_denoiser}
    if any(cell["unadjusted_recovery_attributable"] for cell in cells):
        gate["scientific_status"] = "contains_unadjusted_recovery_candidate"
    elif any(cell["comparison_eligible_for_unadjusted_recovery"] for cell in cells):
        gate["scientific_status"] = "contains_eligible_no_recovery_observed"
    else:
        gate["scientific_status"] = "ineligible_for_unadjusted_recovery"
    record["task_recovery_gate"] = gate


def _set_manifest_scientific_status(manifest: Dict[str, Any], run_gpu: bool) -> None:
    if not run_gpu:
        manifest["scientific_status"] = "not_evaluated"
        return
    statuses = [
        record.get("task_recovery_gate", {}).get("scientific_status")
        for record in manifest.get("conditions", {}).values()
    ]
    if "contains_unadjusted_recovery_candidate" in statuses:
        manifest["scientific_status"] = "contains_unadjusted_recovery_candidate"
    elif "contains_eligible_no_recovery_observed" in statuses:
        manifest["scientific_status"] = "contains_eligible_no_recovery_observed"
    else:
        manifest["scientific_status"] = "ineligible_for_unadjusted_recovery"


def _evaluate_gpu(
    record: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
    source: Dict[str, Any],
    source_dir: Path,
    checkpoints: Dict[str, Dict[str, Any]],
    y_test: np.ndarray,
    test_rec_ids: np.ndarray,
    args: argparse.Namespace,
    result_dir: Path,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("--run-gpu requested but CUDA is unavailable")
    device = _cuda_device(args.gpu)
    loaded = {
        classifier: R._pickle_load_cpu(_checkpoint_path(source_dir, classifier))
        for classifier in args.classifiers
    }
    condition = _condition_key(record["noise_type"], record["snr_db"])
    task_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {}
    prediction_diagnostics: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm, values_256 in arrays.items():
        values_100 = np.ascontiguousarray(R._to100(values_256[:, 0, :]), dtype=np.float32)
        input_sha256 = _assert_prediction_input(
            values_100, record["arms"][arm]["sha256_100"], arm
        )
        task_metrics[arm] = {}
        prediction_diagnostics[arm] = {}
        for classifier, checkpoint in loaded.items():
            metrics, diagnostic = _predict_with_artifact(
                checkpoint, classifier, values_100, y_test, test_rec_ids, device,
                result_dir, condition, arm, "",
            )
            task_metrics[arm][classifier] = metrics
            diagnostic["input_sha256_100"] = input_sha256
            prediction_diagnostics[arm][classifier] = diagnostic
    record["prediction_diagnostics"] = {
        "arms": prediction_diagnostics,
        "denoisers": {},
    }

    replay_gate: Dict[str, Any] = {}
    for classifier in args.classifiers:
        expected = source.get("clean", {}).get(classifier, {}).get("frozen_clean", {})
        difference = _metric_max_abs_difference(
            expected, task_metrics["source_clean_roundtrip"][classifier]
        )
        replay_gate[classifier] = {
            "source_metric_max_abs_diff": difference,
            "passed": bool(difference <= 1e-8),
        }
        if not replay_gate[classifier]["passed"]:
            raise RuntimeError(
                f"frozen checkpoint replay gate failed for {classifier}: {difference}"
            )
    record["gates"]["frozen_clean_checkpoint_replay"] = replay_gate

    denoise_batch = int(
        args.denoise_batch_size
        if args.denoise_batch_size is not None
        else source["run_config"]["denoise_batch_size"]
    )
    record["denoisers"] = {}
    for denoiser in args.denoisers:
        # D(clean) is a task-preservation negative control.  It is evaluated
        # with the same denoiser/checkpoint and downstream classifier as D(noisy).
        denoised_clean_256 = denoise_overlap_add(
            arrays["clean_common"], denoiser, record["noise_type"], args.dataset, False, device,
            trial_batch_size=denoise_batch,
        )
        from denoisers.inference import clear_cache
        clear_cache()
        denoised_clean_256 = np.ascontiguousarray(denoised_clean_256, dtype=np.float32)
        denoised_clean_arm = _arm_record(denoised_clean_256)
        denoised_clean_100 = np.ascontiguousarray(
            R._to100(denoised_clean_256[:, 0, :]), dtype=np.float32
        )
        denoised_clean_input_sha256 = _assert_prediction_input(
            denoised_clean_100, denoised_clean_arm["sha256_100"], "denoised_clean"
        )
        denoised_clean_metrics: Dict[str, Dict[str, Any]] = {}
        denoised_clean_diagnostics: Dict[str, Dict[str, Any]] = {}
        for classifier, checkpoint in loaded.items():
            metrics, diagnostic = _predict_with_artifact(
                checkpoint, classifier, denoised_clean_100, y_test, test_rec_ids, device,
                result_dir, condition, "denoised_clean", denoiser,
            )
            denoised_clean_metrics[classifier] = metrics
            diagnostic["input_sha256_100"] = denoised_clean_input_sha256
            denoised_clean_diagnostics[classifier] = diagnostic

        denoised_256 = denoise_overlap_add(
            arrays["noisy"], denoiser, record["noise_type"], args.dataset, False, device,
            trial_batch_size=denoise_batch,
        )
        clear_cache()
        denoised_256 = np.ascontiguousarray(denoised_256, dtype=np.float32)
        denoised_arm = _arm_record(denoised_256)
        denoised_100 = np.ascontiguousarray(
            R._to100(denoised_256[:, 0, :]), dtype=np.float32
        )
        denoised_input_sha256 = _assert_prediction_input(
            denoised_100, denoised_arm["sha256_100"], "denoised"
        )
        den_metrics: Dict[str, Dict[str, Any]] = {}
        den_diagnostics: Dict[str, Dict[str, Any]] = {}
        for classifier, checkpoint in loaded.items():
            metrics, diagnostic = _predict_with_artifact(
                checkpoint, classifier, denoised_100, y_test, test_rec_ids, device,
                result_dir, condition, "denoised", denoiser,
            )
            den_metrics[classifier] = metrics
            diagnostic["input_sha256_100"] = denoised_input_sha256
            den_diagnostics[classifier] = diagnostic
        record["denoisers"][denoiser] = {
            "denoised_clean": {
                "arm": denoised_clean_arm,
                "task_metrics": denoised_clean_metrics,
                "prediction_diagnostics": denoised_clean_diagnostics,
                "negative_control": "D(clean_common)",
            },
            "arm": denoised_arm,
            "signal_metrics": compute_all_signal_metrics(
                arrays["noisy"], denoised_256, arrays["clean_common"], sfreq=R.RT_SFREQ
            ),
            "task_metrics": den_metrics,
            "prediction_diagnostics": den_diagnostics,
        }
        record["prediction_diagnostics"]["denoisers"][denoiser] = {
            "denoised_clean": denoised_clean_diagnostics,
            "denoised": den_diagnostics,
        }
        del denoised_clean_256, denoised_clean_100, denoised_256, denoised_100

    record["task_metrics"] = task_metrics
    utility: Dict[str, Any] = {}
    for classifier in args.classifiers:
        clean = task_metrics["clean_common"][classifier]["macro_f1"]
        noisy = task_metrics["noisy"][classifier]["macro_f1"]
        utility[classifier] = {
            "clean_common_macro_f1": clean,
            "raw_noisy_macro_f1": noisy,
            "noise_headroom_pp": 100.0 * (clean - noisy),
            "identity_ola_clean_shift_pp": 100.0 * (
                task_metrics["identity_ola_clean"][classifier]["macro_f1"] - clean
            ),
            "identity_ola_noisy_shift_pp": 100.0 * (
                task_metrics["identity_ola_noisy"][classifier]["macro_f1"] - noisy
            ),
            "oracle_vs_clean_common_pp": 100.0 * (
                task_metrics["oracle"][classifier]["macro_f1"] - clean
            ),
            "denoisers": {},
        }
        for denoiser, den_record in record["denoisers"].items():
            den_value = den_record["task_metrics"][classifier]["macro_f1"]
            denoised_clean_value = den_record["denoised_clean"]["task_metrics"][classifier]["macro_f1"]
            utility[classifier]["denoisers"][denoiser] = {
                "denoised_macro_f1": den_value,
                "gain_vs_noisy_pp": 100.0 * (den_value - noisy),
                "delta_vs_clean_common_pp": 100.0 * (den_value - clean),
                "denoised_clean_macro_f1": denoised_clean_value,
                "denoised_clean_delta_vs_clean_common_pp": 100.0 * (denoised_clean_value - clean),
                "negative_control": "D(clean_common)",
            }
    record["task_utility"] = utility
    _build_task_recovery_gate(record, args)
    for checkpoint in loaded.values():
        R._to_device(checkpoint, "cpu")
    torch.cuda.empty_cache()


def _atomic_csv(path: Path, fieldnames: Iterable[str],
                rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _write_tables(result_dir: Path, manifest: Dict[str, Any]) -> None:
    task_fields = [
        "condition", "noise_type", "snr_db", "arm", "denoiser", "classifier",
        "input_sha256_100", "accuracy", "balanced_accuracy", "macro_f1", "kappa",
    ] + [f"f1_class_{i}" for i in range(5)]
    task_rows: List[Dict[str, Any]] = []
    signal_rows: List[Dict[str, Any]] = []
    for condition, record in sorted(manifest.get("conditions", {}).items()):
        for arm, by_classifier in record.get("task_metrics", {}).items():
            arm_hash = record.get("arms", {}).get(arm, {}).get("sha256_100", "")
            for classifier, metrics in by_classifier.items():
                task_rows.append({
                    "condition": condition,
                    "noise_type": record["noise_type"],
                    "snr_db": record["snr_db"],
                    "arm": arm,
                    "denoiser": "",
                    "classifier": classifier,
                    "input_sha256_100": arm_hash,
                    **metrics,
                })
        for denoiser, den_record in record.get("denoisers", {}).items():
            clean_control = den_record.get("denoised_clean", {})
            clean_hash = clean_control.get("arm", {}).get("sha256_100", "")
            for classifier, metrics in clean_control.get("task_metrics", {}).items():
                task_rows.append({
                    "condition": condition,
                    "noise_type": record["noise_type"],
                    "snr_db": record["snr_db"],
                    "arm": "denoised_clean",
                    "denoiser": denoiser,
                    "classifier": classifier,
                    "input_sha256_100": clean_hash,
                    **metrics,
                })
            arm_hash = den_record["arm"]["sha256_100"]
            for classifier, metrics in den_record.get("task_metrics", {}).items():
                task_rows.append({
                    "condition": condition,
                    "noise_type": record["noise_type"],
                    "snr_db": record["snr_db"],
                    "arm": "denoised",
                    "denoiser": denoiser,
                    "classifier": classifier,
                    "input_sha256_100": arm_hash,
                    **metrics,
                })
            signal_rows.append({
                "condition": condition,
                "noise_type": record["noise_type"],
                "snr_db": record["snr_db"],
                "arm": "denoised",
                "denoiser": denoiser,
                **den_record.get("signal_metrics", {}),
            })
        for arm, metrics in record.get("signal_metrics", {}).items():
            signal_rows.append({
                "condition": condition,
                "noise_type": record["noise_type"],
                "snr_db": record["snr_db"],
                "arm": arm,
                "denoiser": "",
                **metrics,
            })
    signal_fields = [
        "condition", "noise_type", "snr_db", "arm", "denoiser",
        "RRMSE", "CC", "SNR_in", "SNR_out", "SNR_improvement",
        "PSD_delta", "PSD_theta", "PSD_alpha", "PSD_beta", "PSD_low_gamma",
    ]
    _atomic_csv(result_dir / "task_metrics_long.csv", task_fields, task_rows)
    _atomic_csv(result_dir / "signal_metrics_long.csv", signal_fields, signal_rows)


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, int(args.cpu_threads)))
    source, source_dir, source_manifest_path, checkpoints = _source_and_checkpoints(args)
    if args.dry_run:
        print("dry-run passed")
        print(f"source={source_manifest_path}")
        print(f"output={_result_dir(args)}")
        print(f"checkpoints={len(checkpoints)} {sorted(checkpoints)}")
        print(f"planned_conditions={len(args.noise_types) * len(args.snr_levels)}")
        print("No split data, CUDA model, denoiser, or output file was opened.")
        return

    split_args = _split_args(source, args)
    spec = R._resolve_split(args.dataset, args.paradigm, args.split)
    data = R._load_split(split_args, spec)
    x_test = np.ascontiguousarray(data["X_test"], dtype=np.float32)
    y_test = np.ascontiguousarray(data["y_test"], dtype=np.int64)
    test_rec_ids = np.ascontiguousarray(data["test_rec_ids"], dtype=np.int64)
    y_gate = _assert_y_true(source_dir, y_test)
    source_256 = np.ascontiguousarray(R._to256(x_test)[:, None, :], dtype=np.float32)

    fresh = _initial_manifest(args, source, source_manifest_path, checkpoints)
    result_dir = _result_dir(args)
    lock = _hold_lock(result_dir / ".v2_probe.lock")
    try:
        manifest, manifest_path = _resume_or_create(result_dir, fresh)
        manifest["status"] = "verifying" if args.verify_only else "evaluating"
        manifest["execution_status"] = manifest["status"]
        manifest["y_true_gate"] = y_gate
        manifest["decode_channel"] = R.sleep.DECODE_CHANNEL[args.dataset]["name"]
        manifest["single_bipolar_policy"]["derivation"] = manifest["decode_channel"]
        manifest["source_clean_roundtrip_sha256_256"] = sha256_array(source_256)
        manifest["source_clean_roundtrip_sha256_100"] = sha256_array(
            np.ascontiguousarray(R._to100(source_256[:, 0, :]), dtype=np.float32)
        )
        split_seed = R._stable_seed(
            R.BASE_SPLIT_SEED, args.dataset, args.paradigm, args.split
        )
        injector = NoiseInjectorV2(
            sfreq=R.RT_SFREQ, seed=43, artifact_partition="test",
            channel_names=[manifest["decode_channel"]],
        )

        for noise_type in args.noise_types:
            injected = injector.inject_dB(
                source_256, noise_type, snr_db=[0.0],
                seed=R._stable_seed(split_seed, "sleep_causal_v2", "test", noise_type),
            )
            for snr_db in args.snr_levels:
                key = _condition_key(noise_type, snr_db)
                record, arrays = _build_condition(source_256, injected, noise_type, snr_db)
                record["provenance"]["channel"]["derivation"] = manifest["decode_channel"]
                record["provenance"]["injection_seed"] = R._stable_seed(
                    split_seed, "sleep_causal_v2", "test", noise_type
                )
                if args.run_gpu:
                    _evaluate_gpu(
                        record, arrays, source, source_dir, checkpoints, y_test,
                        test_rec_ids, args, result_dir,
                    )
                manifest["conditions"][key] = record
                atomic_json_dump(manifest, manifest_path)
                del arrays
            del injected

        _set_manifest_scientific_status(manifest, args.run_gpu)
        manifest["status"] = "verified" if args.verify_only else "complete"
        manifest["execution_status"] = manifest["status"]
        manifest["finished_at"] = datetime.now().isoformat()
        atomic_json_dump(manifest, manifest_path)
        _write_tables(result_dir, manifest)
        print(f"{manifest['status']} v2 sidecar: {manifest_path}")
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    main()
