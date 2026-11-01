#!/usr/bin/env python3
"""Sleep-staging recording index cache + deterministic fold-plan audit.

The sleep decode sources (``/data2/zjp0212``) are an external read-only tree owned
by another account, so unlike the SSVEP/MI caches this one stores *no copies of the
arrays*.  Per recording it writes one small ``manifest.json`` recording the
recording-level identity (person/night/channel/unit/geometry), the source file's
full sha256, per-class counts, and n_epochs -- enough to detect a changed source
and to let the artifact-eval runner and analysis enumerate every split without
ever depending on the external tree's write permissions.  The actual npz arrays
are read on demand by ``tasks/sleep/loader_npz.load_recording``.

Layout (per the sleep-branch plan):

  prepared_cache_sleep_v1/
    plan_audit.json                       # full deterministic schedule snapshot
    {sleepedf78,mass_ss3}/
      files/{recording}/manifest.json     # index only, one per source recording
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from tasks.sleep import loader_npz as sleep
from utils.prepared_cache_v4 import (
    atomic_json_dump,
    canonical_json,
    exclusive_lock,
    sha256_file,
    sha256_json,
)

PIPELINE_REVISION = "sleep_index_cache_v1"
SCHEMA_VERSION = 1


# --------------------------------------------------------------------------- #
# Recording identity (the contract each manifest must satisfy)
# --------------------------------------------------------------------------- #
def build_recording_identity(
    dataset: str, recording: str, x: np.ndarray, y: np.ndarray,
) -> Dict[str, Any]:
    """Deterministic identity dict derived from the parse rule + the real arrays.

    Geometry and class counts come from the actual npz content read once at build
    time.  Everything in the dict is a pure function of (dataset, recording) plus
    the file content, so a re-run reproduces it exactly (content permitting).
    """
    info = sleep.recording_info(dataset, recording)
    chan = sleep.DECODE_CHANNEL[dataset]
    return {
        "dataset": dataset,
        "recording": recording,
        "person": info["person"],
        "night": info["night"],
        "group_letter": info["group_letter"],
        "n_nights": info["n_nights"],
        "decode_channel": chan["name"],
        "decode_channel_index": chan["index"],
        "unit": "uV",
        "unit_scale": float(sleep.UNIT_SCALE[dataset]),
        "sfreq": sleep.FS,
        "epoch_points": sleep.EPOCH_POINTS,
        "n_source_channels": int(x.shape[1]) if x.ndim == 3 else 1,
        "source_dtype": str(np.asarray(x).dtype),
        "n_epochs": int(len(y)),
        "class_counts": [int(v) for v in np.bincount(y, minlength=sleep.N_CLASSES)],
        "n_classes": sleep.N_CLASSES,
        "stage_names": sleep.STAGE_NAMES,
    }


def identity_sha256(identity: Dict[str, Any]) -> str:
    return sha256_json(identity)


def recording_manifest_path(cache_root: Path, dataset: str, recording: str) -> Path:
    return cache_root / dataset / "files" / recording / "manifest.json"


def expected_identity(dataset: str, recording: str) -> Dict[str, Any]:
    """Reconstruct the *structural* part of an identity without reading the source.

    Used by load-time verification: the baked-in identity must at least agree with
    the parse rule for the fields that are filename-deterministic.  Content-derived
    fields (geometry/class counts) are covered by the recorded source sha256.
    """
    info = sleep.recording_info(dataset, recording)
    chan = sleep.DECODE_CHANNEL[dataset]
    return {
        "dataset": dataset,
        "recording": recording,
        "person": info["person"],
        "night": info["night"],
        "group_letter": info["group_letter"],
        "n_nights": info["n_nights"],
        "decode_channel": chan["name"],
        "decode_channel_index": chan["index"],
        "unit": "uV",
        "unit_scale": float(sleep.UNIT_SCALE[dataset]),
        "sfreq": sleep.FS,
        "epoch_points": sleep.EPOCH_POINTS,
    }


def load_recording_index(
    cache_root: Path, dataset: str, recording: str, verify_source: bool = False,
) -> Dict[str, Any]:
    """Read + verify one recording's index manifest (no source read by default)."""
    manifest_path = recording_manifest_path(cache_root, dataset, recording)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Sleep index cache missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Sleep index cache incomplete: {manifest_path}")
    identity = manifest["identity"]
    expected = expected_identity(dataset, recording)
    for key, value in expected.items():
        if identity.get(key) != value:
            raise ValueError(f"Sleep index identity mismatch ({key}): {manifest_path}")
    if verify_source:
        for source in manifest.get("sources", []):
            current = sha256_file(Path(source["path"]))
            if current != source["sha256"]:
                raise ValueError(
                    f"Sleep source changed since build: {source['path']}")
    return manifest


# --------------------------------------------------------------------------- #
# Per-recording build
# --------------------------------------------------------------------------- #
def build_recording_index(
    dataset: str, recording: str, cache_root: Path,
    source_hash: bool = True,
) -> Path:
    """Build (or verify) one recording's index manifest; returns its directory."""
    path = sleep.source_dir(dataset) / f"{recording}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing source npz: {path}")

    manifest_path = recording_manifest_path(cache_root, dataset, recording)
    if manifest_path.is_file():
        load_recording_index(cache_root, dataset, recording)  # raises on mismatch
        return manifest_path.parent

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(manifest_path.parent / ".build.lock", wait=True):
        if manifest_path.is_file():
            load_recording_index(cache_root, dataset, recording)
            return manifest_path.parent
        with np.load(path, allow_pickle=True) as z:
            x = np.asarray(z["x"])
            y = np.asarray(z["y"])
        # Validate against the loader contract up front (geometry, labels, units
        # range is not range-checked: sleep amplitude varies legitimately).
        identity = build_recording_identity(dataset, recording, x, y)
        if len(x) != len(y):
            raise ValueError(f"x/y length mismatch in {recording}")
        if x.shape[-1] != sleep.EPOCH_POINTS:
            raise ValueError(f"unexpected points in {recording}: {x.shape}")
        if not set(np.unique(y)).issubset(set(range(sleep.N_CLASSES))):
            raise ValueError(f"unexpected labels in {recording}")
        del x, y
        sources = [{
            "path": str(path),
            "sha256": sha256_file(path) if source_hash else None,
            "recording": recording,
        }]
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "pipeline_revision": PIPELINE_REVISION,
            "status": "complete",
            "identity": identity,
            "identity_sha256": identity_sha256(identity),
            "sources": sources,
            "arrays": {},               # index-only cache: arrays live in the source
            "created_at": datetime.now().isoformat(),
        }
        atomic_json_dump(manifest, manifest_path)
    load_recording_index(cache_root, dataset, recording)
    return manifest_path.parent


# --------------------------------------------------------------------------- #
# plan_audit.json: the deterministic full schedule, snapshotted once
# --------------------------------------------------------------------------- #
def _plan_payload() -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "pipeline_revision": PIPELINE_REVISION,
        "generated_by": "prepare_sleep_cache_v1.py",
        "n_subject_wise_folds": dict(sleep.SUBJECT_WISE_FOLDS),
        "datasets": {},
    }
    for dataset in sleep.DATASETS:
        folds = []
        for entry in sleep.subject_wise_folds(dataset):
            folds.append({
                "fold": entry["fold"],
                "train_persons": entry["train_persons"],
                "val_persons": entry["val_persons"],
                "test_persons": entry["test_persons"],
            })
        ds = {
            "recordings": sleep.list_recordings(dataset),
            "persons": sleep.subject_order(dataset),
            "subject_wise_folds": folds,
            "fold_of_person": {
                str(person): sleep.subject_wise_fold_of_person(dataset, person)
                for person in sleep.subject_order(dataset)
            },
        }
        payload["datasets"][dataset] = ds
    # cross_night lives only on sleepedf78.
    cn = sleep.cross_night_plan()
    payload["datasets"]["sleepedf78"]["cross_night"] = cn
    return payload


def write_plan_audit(cache_root: Path) -> Path:
    audit_path = cache_root / "plan_audit.json"
    payload = _plan_payload()
    payload["plan_sha256"] = sha256_json(payload)
    atomic_json_dump(payload, audit_path)
    return audit_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(sleep.DATASETS) + ["all"],
                        default="all")
    parser.add_argument("--cache-dir", type=Path, default=Path("prepared_cache_sleep_v1"))
    parser.add_argument("--recordings", nargs="+", default=None,
                        help="restrict to these recording stems (debug)")
    parser.add_argument("--no-source-hash", action="store_true",
                        help="skip full source-file sha256 (smoke only)")
    args = parser.parse_args()

    cache_root = args.cache_dir
    datasets = list(sleep.DATASETS) if args.dataset == "all" else [args.dataset]
    total = 0
    for dataset in datasets:
        recordings = sleep.list_recordings(dataset)
        if args.recordings is not None:
            recordings = [r for r in recordings if r in set(args.recordings)]
            missing = sorted(set(args.recordings) - set(sleep.list_recordings(dataset)))
            if missing:
                raise SystemExit(f"unknown recordings: {missing}")
        for recording in recordings:
            directory = build_recording_index(
                dataset, recording, cache_root, source_hash=not args.no_source_hash)
            print(f"complete {dataset}/{recording} -> {directory}", flush=True)
            total += 1
    audit_path = write_plan_audit(cache_root)
    print(f"plan_audit -> {audit_path} ({total} recordings indexed)", flush=True)


if __name__ == "__main__":
    main()
