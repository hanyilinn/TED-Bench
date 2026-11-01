#!/usr/bin/env python3
"""Read-only Phase-2 sleep replay for the missing DA-on-raw-noisy arm.

The Phase-2 runner evaluates each denoiser-aware (DA) classifier on its matching
*denoised* test input, but does not score that same DA checkpoint on the raw-noisy
input.  This sidecar fills that single missing comparison without mutating an
active result tree:

    results_sleep_phase2_da_raw_replay_YYYYMMDD/
      {dataset}/{paradigm}/{split}/manifest.json
      {dataset}/{paradigm}/{split}/metrics.csv

For every selected (condition, denoiser, classifier), it rebuilds the exact
Phase-1/2 raw-noisy test array, checks ``noisy_sha256`` in the source manifest,
and scores the DA checkpoint on:

* ``clean_common``: clean -> 256 Hz -> 100 Hz, matching Phase-2's clean cell;
* ``raw_noisy``: clean -> 256 Hz -> injected noise -> 100 Hz;
* ``denoised``: the matching denoiser's output on that same noisy realization.

The denoised input is also SHA256-gated against Phase 1 and its DA metrics are
recorded against the source cell.  Existing Phase-2 manifests, queue scripts,
and runners are never edited.

Examples
--------
Inspect one completed shard without loading data or CUDA::

    python scripts/replay_sleep_phase2_da_raw_noisy.py \
      --dataset mass_ss3 --paradigm subject_wise --split fold_01 --dry-run

CPU-only reconstruction gates (no decode)::

    python scripts/replay_sleep_phase2_da_raw_noisy.py \
      --dataset mass_ss3 --paradigm subject_wise --split fold_01 --verify-only

Run after a GPU is deliberately free::

    python scripts/replay_sleep_phase2_da_raw_noisy.py \
      --dataset mass_ss3 --paradigm subject_wise --split fold_01 --gpu 0 \
      --conditions ECG_0.0dB --denoisers EEGDnet
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import platform
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import run_sleep_artifact_eval as R  # noqa: E402
from denoisers.inference import clear_cache  # noqa: E402
from utils.denoising_windows import denoise_overlap_add  # noqa: E402
from utils.noise_injector_v2 import NoiseInjectorV2  # noqa: E402
from utils.prepared_cache_v4 import (  # noqa: E402
    atomic_json_dump, sha256_array, sha256_file, sha256_json,
)

PIPELINE_REVISION = "sleep_phase2_da_raw_noisy_replay_v1"
SOURCE_ROOT = PROJECT_ROOT / "results_sleep_artifact_eval_v1"
DEFAULT_SAVE_ROOT = PROJECT_ROOT / (
    f"results_sleep_phase2_da_raw_replay_{datetime.now():%Y%m%d}")
INPUT_ARMS = ("clean_common", "raw_noisy", "denoised")
INJECTOR_SEED = 43  # Mirrors run_sleep_artifact_eval.py / run_sleep_phase2_eval.py.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(R.DATASETS), required=True)
    parser.add_argument("--paradigm", choices=list(R.PARADIGMS), required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="source condition keys; default: every stored condition")
    parser.add_argument("--classifiers", nargs="+", choices=list(R.CLASSIFIERS),
                        default=list(R.CLASSIFIERS))
    parser.add_argument("--denoisers", nargs="+", default=list(R.DENOISERS))
    parser.add_argument("--source-save-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--save-root", type=Path, default=DEFAULT_SAVE_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=R._DEFAULT_CACHE)
    parser.add_argument("--denoise-batch-size", type=int, default=None,
                        help="default: the split's recorded Phase-2 batch size")
    parser.add_argument("--dry-run", action="store_true",
                        help="inspect source completion and DA checkpoints only")
    parser.add_argument("--verify-only", action="store_true",
                        help="rebuild split and SHA-gate raw-noisy arrays; no CUDA decode")
    parser.add_argument("--force", action="store_true",
                        help="recompute selected sidecar cells already present")
    return parser.parse_args()


def _absolute_root(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _source_dir(args: argparse.Namespace) -> Path:
    return (_absolute_root(args.source_save_root) / args.dataset /
            args.paradigm / args.split)


def _result_dir(args: argparse.Namespace) -> Path:
    return (_absolute_root(args.save_root) / args.dataset /
            args.paradigm / args.split)


def _checkpoint_path(source_dir: Path, denoiser: str, classifier: str) -> Path:
    return (source_dir / "classifier_checkpoints" / "denoiser_aware" /
            denoiser / classifier / "classifier.pkl")


def _cell_key(*parts: str) -> str:
    return "/".join(parts)


def _hold_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        handle.close()
        raise RuntimeError(f"sidecar shard is already running: {path}") from error
    return handle


def _split_args(source: Dict[str, Any], args: argparse.Namespace) -> argparse.Namespace:
    config = source.get("run_config")
    if not isinstance(config, dict):
        raise RuntimeError("source manifest has no run_config")
    required = ("max_fit_epochs", "max_val_epochs", "max_test_epochs",
                "model_seed", "denoise_batch_size")
    absent = [key for key in required if key not in config]
    if absent:
        raise RuntimeError(f"source run_config misses {absent}")
    return argparse.Namespace(
        dataset=source["dataset"],
        paradigm=source["paradigm"],
        split=source["split"],
        cache_dir=_absolute_root(args.cache_dir),
        max_fit_epochs=config["max_fit_epochs"],
        max_val_epochs=config["max_val_epochs"],
        max_test_epochs=config["max_test_epochs"],
        verify_cache_hashes=False,
        model_seed=config["model_seed"],
        denoise_batch_size=(int(args.denoise_batch_size)
                            if args.denoise_batch_size is not None
                            else int(config["denoise_batch_size"])),
    )


def _select_conditions(source: Dict[str, Any], requested: Optional[Sequence[str]]) -> List[str]:
    stored = source.get("conditions")
    if not isinstance(stored, dict) or not stored:
        raise RuntimeError("source manifest has no completed condition grid")
    keys = list(requested) if requested is not None else sorted(stored)
    absent = [key for key in keys if key not in stored]
    if absent:
        raise ValueError(f"conditions absent from source manifest: {absent}")
    return keys


def _assert_source_runtime(source: Dict[str, Any]) -> Dict[str, str]:
    """Require the numeric runtime recorded by Phase 1 for byte-level gates.

    The source manifests predate this sidecar and did not store raw noisy arrays.
    NumPy/SciPy numerical kernels can change low-order bits across environments, so
    accepting a SHA mismatch from another interpreter would falsely look like an
    injection or data-provenance failure.
    """
    expected = source.get("runtime")
    actual = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": R.scipy.__version__,
    }
    if not isinstance(expected, dict):
        return actual
    required = ("python", "numpy", "scipy")
    mismatches = [
        f"{key}: source={expected.get(key)!r}, current={actual[key]!r}"
        for key in required if expected.get(key) is not None
        and str(expected[key]) != actual[key]
    ]
    if mismatches:
        detail = "; ".join(mismatches)
        raise RuntimeError(
            "runtime gate failed before reconstruction (" + detail + "). "
            "Use the source environment, e.g. "
            "/home/ylhan/.conda/envs/ylhan/bin/python "
            "scripts/replay_sleep_phase2_da_raw_noisy.py ...")
    return actual


def _check_source(
    source: Dict[str, Any], source_dir: Path, args: argparse.Namespace,
    conditions: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Validate the completed source shard and gate every selected DA checkpoint.

    A sidecar result is meaningful only if its loaded checkpoint is exactly the one
    recorded by Phase 2.  File presence alone is insufficient because a later
    overwrite can leave an otherwise-complete manifest behind.
    """
    if source.get("status") != "complete":
        raise RuntimeError(f"source status={source.get('status')!r}, expected 'complete'")
    if source.get("phase2_status") != "complete":
        raise RuntimeError(
            f"source phase2_status={source.get('phase2_status')!r}, expected 'complete'")
    if (source.get("dataset"), source.get("paradigm"), source.get("split")) != (
            args.dataset, args.paradigm, args.split):
        raise RuntimeError("source manifest identity disagrees with CLI")
    unknown = sorted(set(args.denoisers) - set(R.DENOISERS))
    if unknown:
        raise ValueError(f"unsupported denoisers: {unknown}")

    training = source.get("phase2_training", {})
    errors: List[str] = []
    checkpoint_identities: Dict[str, Dict[str, Any]] = {}
    for denoiser in args.denoisers:
        for classifier in args.classifiers:
            training_key = f"denoiser_aware/{denoiser}/{classifier}"
            entry = training.get(training_key)
            path = _checkpoint_path(source_dir, denoiser, classifier)
            if not isinstance(entry, dict):
                errors.append(f"manifest training entry {training_key}")
                continue
            for field, expected in (("protocol", "denoiser_aware"),
                                    ("denoiser", denoiser),
                                    ("classifier", classifier)):
                if entry.get(field) != expected:
                    errors.append(
                        f"{training_key}: manifest {field}={entry.get(field)!r}, "
                        f"expected {expected!r}")
            record = entry.get("checkpoint")
            if not isinstance(record, dict):
                errors.append(f"{training_key}: no checkpoint record")
                continue
            expected_path = record.get("path")
            expected_sha = record.get("sha256")
            expected_size = record.get("size_bytes")
            if expected_path != path.name:
                errors.append(
                    f"{training_key}: checkpoint path={expected_path!r}, "
                    f"expected {path.name!r}")
            if not isinstance(expected_sha, str) or len(expected_sha) != 64:
                errors.append(f"{training_key}: invalid checkpoint sha256")
            if not isinstance(expected_size, int):
                errors.append(f"{training_key}: invalid checkpoint size_bytes")
            if not path.is_file():
                errors.append(f"checkpoint {path}")
                continue
            actual_size = int(path.stat().st_size)
            actual_sha = sha256_file(path)
            if expected_size != actual_size:
                errors.append(
                    f"{training_key}: checkpoint size {actual_size} != "
                    f"manifest {expected_size}")
            if expected_sha != actual_sha:
                errors.append(
                    f"{training_key}: checkpoint sha256 {actual_sha} != "
                    f"manifest {expected_sha}")
            if (expected_path == path.name and isinstance(expected_sha, str)
                    and len(expected_sha) == 64 and isinstance(expected_size, int)
                    and expected_size == actual_size and expected_sha == actual_sha):
                checkpoint_identities[training_key] = {
                    "path": str(path.relative_to(source_dir)),
                    "sha256": actual_sha,
                    "size_bytes": actual_size,
                }

    for condition_key in conditions:
        condition = source["conditions"][condition_key]
        if not condition.get("noisy_sha256"):
            errors.append(f"{condition_key}: noisy_sha256")
        for denoiser in args.denoisers:
            den_block = condition.get("denoisers", {}).get(denoiser)
            if not isinstance(den_block, dict):
                errors.append(f"{condition_key}: denoiser {denoiser}")
                continue
            if not den_block.get("denoised_sha256"):
                errors.append(f"{condition_key}/{denoiser}: denoised_sha256")
            for classifier in args.classifiers:
                if den_block.get("classifiers", {}).get(classifier, {}).get(
                        "denoiser_aware") is None:
                    errors.append(
                        f"{condition_key}/{denoiser}/{classifier}: stored DA metrics")
    if errors:
        rendered = "\n  - ".join(errors)
        raise RuntimeError(f"source shard is incomplete or has drifted:\n  - {rendered}")
    return checkpoint_identities

def _gate_y_true(source: Dict[str, Any], source_dir: Path, y_test: np.ndarray) -> None:
    record = (source.get("array_records") or {}).get("y_true")
    if not isinstance(record, dict) or not record.get("path"):
        raise RuntimeError("source manifest has no y_true array record")
    path = source_dir / record["path"]
    if not path.is_file():
        raise FileNotFoundError(f"missing source y_true array: {path}")
    stored = np.load(path)
    if stored.shape != y_test.shape or not np.array_equal(stored, y_test):
        raise RuntimeError(
            f"y_true gate failed: rebuilt {y_test.shape} differs from stored {stored.shape}")


def _metrics_difference(expected: Optional[Dict[str, Any]], actual: Dict[str, Any]) -> Optional[float]:
    """Maximum scalar difference, or None when a historical reference is absent."""
    if not isinstance(expected, dict):
        return None
    common = [key for key in expected
              if key in actual and isinstance(expected[key], (int, float))
              and not isinstance(expected[key], bool)]
    if not common:
        return None
    return max(abs(float(expected[key]) - float(actual[key])) for key in common)


def _write_csv(path: Path, cells: Dict[str, Dict[str, Any]]) -> None:
    metric_names = sorted({metric for entry in cells.values()
                           for metric, value in entry.get("metrics", {}).items()
                           if isinstance(value, (int, float)) and not isinstance(value, bool)})
    fields = ["cell_key", "arm", "condition", "noise_type", "snr_db", "denoiser",
              "classifier", "input_sha256", "source_metric_max_abs_diff"] + metric_names
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="",
                                     dir=path.parent, prefix=f".{path.name}.",
                                     suffix=".partial", delete=False) as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for cell_key in sorted(cells):
            entry = cells[cell_key]
            row = {field: entry.get(field) for field in fields}
            row["cell_key"] = cell_key
            row.update(entry.get("metrics", {}))
            writer.writerow(row)
        handle.flush()
    temporary.replace(path)


def _write_snapshot(replay: Dict[str, Any], manifest_path: Path, csv_path: Path) -> None:
    atomic_json_dump(replay, manifest_path)
    _write_csv(csv_path, replay["cells"])


def _new_replay(source: Dict[str, Any], source_manifest_path: Path,
                source_dir: Path, split_args: argparse.Namespace,
                args: argparse.Namespace, conditions: Sequence[str],
                checkpoint_identities: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "pipeline_revision": PIPELINE_REVISION,
        "dataset": args.dataset,
        "paradigm": args.paradigm,
        "split": args.split,
        "split_seed": int(source["split_seed"]),
        "conditions": list(conditions),
        "denoisers": list(args.denoisers),
        "classifiers": list(args.classifiers),
        "arms": list(INPUT_ARMS),
        "denoise_batch_size": int(split_args.denoise_batch_size),
        "source": {
            "manifest": str(source_manifest_path),
            "manifest_sha256": sha256_file(source_manifest_path),
            "source_dir": str(source_dir),
            "phase2_identity_sha256": source.get("phase2_identity_sha256"),
            "phase2_run_config": source.get("phase2_run_config"),
            "code_sha256": source.get("code_sha256"),
            "code_sha256_now": R._code_identity(),
            "da_checkpoint_identities": checkpoint_identities,
            "da_checkpoint_identity_sha256": sha256_json(checkpoint_identities),
        },
        "verification": {},
        "cells": {},
        "status": "running",
        "started_at": datetime.now().isoformat(),
    }


def _resume_or_create(
    result_dir: Path, source: Dict[str, Any], source_manifest_path: Path,
    source_dir: Path, split_args: argparse.Namespace, args: argparse.Namespace,
    conditions: Sequence[str], checkpoint_identities: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], Path, Path]:
    manifest_path = result_dir / "manifest.json"
    csv_path = result_dir / "metrics.csv"
    source_sha = sha256_file(source_manifest_path)
    if manifest_path.is_file():
        replay = _read_json(manifest_path)
        old_sha = replay.get("source", {}).get("manifest_sha256")
        if old_sha != source_sha:
            raise RuntimeError(
                "source manifest changed since this sidecar was created; choose a new "
                "--save-root rather than mixing provenance")
        old_checkpoints = replay.get("source", {}).get("da_checkpoint_identities")
        old_checkpoint_sha = replay.get("source", {}).get("da_checkpoint_identity_sha256")
        current_checkpoint_sha = sha256_json(checkpoint_identities)
        if (old_checkpoints != checkpoint_identities
                or old_checkpoint_sha != current_checkpoint_sha):
            raise RuntimeError(
                "DA checkpoint identity changed since this sidecar was created; choose "
                "a new --save-root rather than mixing checkpoint provenance")
        replay["status"] = "running"
        replay.pop("finished_at", None)
        replay["conditions"] = sorted(set(replay.get("conditions", [])) | set(conditions))
        replay["denoisers"] = sorted(set(replay.get("denoisers", [])) | set(args.denoisers))
        replay["classifiers"] = sorted(set(replay.get("classifiers", [])) | set(args.classifiers))
    else:
        replay = _new_replay(source, source_manifest_path, source_dir, split_args,
                             args, conditions, checkpoint_identities)
        atomic_json_dump(source, result_dir / "replay_source.json")
    return replay, manifest_path, csv_path


def _store_cell(replay: Dict[str, Any], key: str, entry: Dict[str, Any]) -> None:
    replay["cells"][key] = entry


def _needs(replay: Dict[str, Any], key: str, force: bool) -> bool:
    return force or key not in replay.get("cells", {})


def _make_noisy_inputs(
    source: Dict[str, Any], X_test_256: np.ndarray, conditions: Sequence[str],
    args: argparse.Namespace,
) -> Iterable[Tuple[str, Dict[str, Any], np.ndarray, np.ndarray]]:
    """Yield (key, source condition, noisy256, noisy100), SHA-gated in source order."""
    split_seed = int(source["split_seed"])
    if R._stable_seed(R.BASE_SPLIT_SEED, args.dataset, args.paradigm,
                      args.split) != split_seed:
        raise RuntimeError("split_seed no longer reproduces the source manifest")
    channel_name = source.get("decode_channel")
    if not channel_name:
        raise RuntimeError("source manifest has no decode_channel")
    injector = NoiseInjectorV2(sfreq=R.RT_SFREQ, seed=INJECTOR_SEED,
                               artifact_partition="test", channel_names=[channel_name])
    grouped: Dict[str, List[str]] = {}
    for condition_key in conditions:
        grouped.setdefault(source["conditions"][condition_key]["noise_type"], []).append(
            condition_key)
    for noise_type, keys in sorted(grouped.items()):
        injected = injector.inject_dB(
            X_test_256, noise_type, snr_db=[0.0],
            seed=R._stable_seed(split_seed, "test", noise_type))
        for condition_key in keys:
            condition = source["conditions"][condition_key]
            scale = 10.0 ** (-0.05 * float(condition["snr_db"]))
            noisy_256 = X_test_256 + injected["noise"] * scale
            noisy_100 = R._to100(noisy_256[:, 0, :])
            digest = sha256_array(noisy_100)
            expected = condition["noisy_sha256"]
            if digest != expected:
                raise RuntimeError(
                    f"noisy SHA256 gate failed for {condition_key}: {digest} != {expected}")
            yield condition_key, condition, noisy_256, noisy_100
        del injected


def _clean_reference(source: Dict[str, Any], denoiser: str,
                     classifier: str) -> Optional[Dict[str, Any]]:
    return (source.get("clean", {}).get(classifier, {}).get("denoiser_aware", {})
            .get(denoiser))


def _append_clean_cells(
    replay: Dict[str, Any], manifest_path: Path, csv_path: Path,
    checkpoints: Dict[str, Dict[str, Any]], source: Dict[str, Any],
    clean_100: np.ndarray, clean_sha: str, y_test: np.ndarray,
    test_rec_ids: np.ndarray, args: argparse.Namespace, device: str,
) -> None:
    for denoiser in args.denoisers:
        for classifier in args.classifiers:
            key = _cell_key("clean_common", denoiser, classifier)
            if not _needs(replay, key, args.force):
                continue
            metrics = R._predict_metrics(checkpoints[denoiser][classifier], classifier,
                                         clean_100, y_test, test_rec_ids, device)
            expected = _clean_reference(source, denoiser, classifier)
            _store_cell(replay, key, {
                "arm": "clean_common", "condition": None, "noise_type": None,
                "snr_db": None, "denoiser": denoiser, "classifier": classifier,
                "input_sha256": clean_sha, "metrics": metrics,
                "source_metrics_available": expected is not None,
                "source_metric_max_abs_diff": _metrics_difference(expected, metrics),
            })
            _write_snapshot(replay, manifest_path, csv_path)
            print(f"clean_common {denoiser}/{classifier} "
                  f"macro_f1={metrics['macro_f1']:.4f}", flush=True)


def _append_condition_cells(
    replay: Dict[str, Any], manifest_path: Path, csv_path: Path,
    checkpoints: Dict[str, Dict[str, Any]], source: Dict[str, Any],
    condition_key: str, condition: Dict[str, Any], noisy_256: np.ndarray,
    noisy_100: np.ndarray, y_test: np.ndarray, test_rec_ids: np.ndarray,
    split_args: argparse.Namespace, args: argparse.Namespace, device: str,
) -> None:
    raw_sha = sha256_array(noisy_100)
    for denoiser in args.denoisers:
        for classifier in args.classifiers:
            key = _cell_key("raw_noisy", condition_key, denoiser, classifier)
            if not _needs(replay, key, args.force):
                continue
            metrics = R._predict_metrics(checkpoints[denoiser][classifier], classifier,
                                         noisy_100, y_test, test_rec_ids, device)
            _store_cell(replay, key, {
                "arm": "raw_noisy", "condition": condition_key,
                "noise_type": condition["noise_type"], "snr_db": float(condition["snr_db"]),
                "denoiser": denoiser, "classifier": classifier,
                "input_sha256": raw_sha, "metrics": metrics,
                "source_metrics_available": False,
                "source_metric_max_abs_diff": None,
            })
            _write_snapshot(replay, manifest_path, csv_path)
            print(f"raw_noisy {condition_key}/{denoiser}/{classifier} "
                  f"macro_f1={metrics['macro_f1']:.4f}", flush=True)

        pending = [classifier for classifier in args.classifiers if _needs(
            replay, _cell_key("denoised", condition_key, denoiser, classifier), args.force)]
        if not pending:
            continue
        denoised_256 = denoise_overlap_add(
            noisy_256, denoiser, condition["noise_type"], args.dataset, False, device,
            trial_batch_size=split_args.denoise_batch_size)
        clear_cache()
        denoised_100 = R._to100(denoised_256[:, 0, :])
        denoised_sha = sha256_array(denoised_100)
        expected_sha = condition["denoisers"][denoiser]["denoised_sha256"]
        if denoised_sha != expected_sha:
            raise RuntimeError(
                f"denoised SHA256 gate failed for {condition_key}/{denoiser}: "
                f"{denoised_sha} != {expected_sha}")
        for classifier in pending:
            key = _cell_key("denoised", condition_key, denoiser, classifier)
            metrics = R._predict_metrics(checkpoints[denoiser][classifier], classifier,
                                         denoised_100, y_test, test_rec_ids, device)
            expected = (condition["denoisers"][denoiser]["classifiers"]
                        [classifier]["denoiser_aware"])
            _store_cell(replay, key, {
                "arm": "denoised", "condition": condition_key,
                "noise_type": condition["noise_type"], "snr_db": float(condition["snr_db"]),
                "denoiser": denoiser, "classifier": classifier,
                "input_sha256": denoised_sha, "metrics": metrics,
                "source_metrics_available": True,
                "source_metric_max_abs_diff": _metrics_difference(expected, metrics),
            })
            _write_snapshot(replay, manifest_path, csv_path)
            print(f"denoised {condition_key}/{denoiser}/{classifier} "
                  f"macro_f1={metrics['macro_f1']:.4f}", flush=True)
        del denoised_256, denoised_100


def main() -> None:
    args = parse_args()
    torch.set_num_threads(2)
    source_dir = _source_dir(args)
    source_manifest_path = source_dir / "manifest.json"
    if not source_manifest_path.is_file():
        raise SystemExit(f"no source manifest at {source_manifest_path}")
    source = _read_json(source_manifest_path)
    conditions = _select_conditions(source, args.conditions)
    checkpoint_identities = _check_source(source, source_dir, args, conditions)
    checkpoint_identity_sha = sha256_json(checkpoint_identities)
    runtime = _assert_source_runtime(source)
    split_args = _split_args(source, args)

    if args.dry_run:
        n_ckpts = len(args.denoisers) * len(args.classifiers)
        n_raw = len(conditions) * n_ckpts
        print("dry-run passed", flush=True)
        print(f"source={source_manifest_path}", flush=True)
        print(f"sidecar={_result_dir(args)}", flush=True)
        print(f"conditions={len(conditions)} checkpoints={n_ckpts} "
              f"planned_raw_noisy_cells={n_raw}", flush=True)
        print("runtime=" + json.dumps(runtime, sort_keys=True), flush=True)
        print(f"gated_da_checkpoints={len(checkpoint_identities)} "
              f"identity_sha256={checkpoint_identity_sha}", flush=True)
        print("No split data, CUDA model, denoiser, or result file was opened.", flush=True)
        return

    spec = R._resolve_split(args.dataset, args.paradigm, args.split)
    data = R._load_split(split_args, spec)
    X_test = np.asarray(data["X_test"], dtype=np.float32)
    y_test = np.asarray(data["y_test"], dtype=np.int64)
    test_rec_ids = np.asarray(data["test_rec_ids"], dtype=np.int64)
    _gate_y_true(source, source_dir, y_test)
    X_test_256 = R._to256(X_test)[:, None, :]

    # Complete every raw-noisy gate before loading a CUDA classifier.  A second,
    # deterministic reconstruction pass below keeps memory bounded to one condition.
    verified_conditions: List[str] = []
    for condition_key, _condition, noisy_256, noisy_100 in _make_noisy_inputs(
            source, X_test_256, conditions, args):
        verified_conditions.append(condition_key)
        del noisy_256, noisy_100
    print(f"noisy SHA256 gate passed for {len(verified_conditions)} conditions", flush=True)
    if args.verify_only:
        print("verify-only passed; no CUDA model, denoiser, or result file was opened.",
              flush=True)
        return

    started = time.time()
    result_dir = _result_dir(args)
    lock = _hold_lock(result_dir / ".sidecar.lock")
    try:
        replay, replay_manifest_path, csv_path = _resume_or_create(
            result_dir, source, source_manifest_path, source_dir, split_args, args,
            conditions, checkpoint_identities)
        replay["verification"].update({
            "y_true_matches": True,
            "noisy_sha256_verified": verified_conditions,
            "da_checkpoint_identity_sha256": checkpoint_identity_sha,
            "da_checkpoints_verified": sorted(checkpoint_identities),
        })
        _write_snapshot(replay, replay_manifest_path, csv_path)

        checkpoints: Dict[str, Dict[str, Any]] = {
            denoiser: {
                classifier: R._pickle_load_cpu(_checkpoint_path(
                    source_dir, denoiser, classifier))
                for classifier in args.classifiers
            }
            for denoiser in args.denoisers
        }
        device = f"cuda:{args.gpu}"
        clean_100 = R._to100(X_test_256[:, 0, :])
        _append_clean_cells(replay, replay_manifest_path, csv_path, checkpoints,
                            source, clean_100, sha256_array(clean_100), y_test,
                            test_rec_ids, args, device)
        del clean_100
        for condition_key, condition, noisy_256, noisy_100 in _make_noisy_inputs(
                source, X_test_256, conditions, args):
            _append_condition_cells(
                replay, replay_manifest_path, csv_path, checkpoints, source,
                condition_key, condition, noisy_256, noisy_100, y_test, test_rec_ids,
                split_args, args, device)
            del noisy_256, noisy_100
        replay["status"] = "complete"
        replay["finished_at"] = datetime.now().isoformat()
        replay["runtime_seconds"] = time.time() - started
        _write_snapshot(replay, replay_manifest_path, csv_path)
        print(f"sidecar complete: {replay_manifest_path}", flush=True)
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    main()
