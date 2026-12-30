#!/usr/bin/env python3
"""Slice the existing OpenBMI prepared caches to a 20-channel sensorimotor
montage (FC/C/CP rings), producing new immutable caches for the
montage-sensitivity experiment.

Channels kept (in original order):
    FC5 FC1 FC2 FC6 FC3 FC4 | C5 C3 C1 Cz C2 C4 C6 | CP5 CP1 CP2 CP6 CP3 CPz CP4

The new caches reuse every other property of the source caches (trial order,
UIDs, labels, hashing scheme); provenance records link back to the 62-channel
sources, so the 20-channel results remain traceable to the formal caches.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.prepared_cache_v4 import (
    atomic_json_dump,
    atomic_save_array,
    joint_record_hash,
    load_array,
    sha256_array,
)

SM20_CHANNELS = [
    "FC5", "FC1", "FC2", "FC6", "FC3", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP1", "CP2", "CP6", "CP3", "CPz", "CP4",
]
MONTAGE_REVISION = "openbmi_sm20_montage_v1"


def _indices(channel_names) -> np.ndarray:
    names = list(channel_names)
    missing = [c for c in SM20_CHANNELS if c not in names]
    if missing:
        raise ValueError(f"Channels not found in source montage: {missing}")
    return np.asarray([names.index(c) for c in SM20_CHANNELS])


def _slice_record(root: Path, record: Dict[str, Any], idx: np.ndarray,
                  out_root: Path, name: str) -> Dict[str, Any]:
    array = load_array(root, record, verify_hash=False)
    sliced = np.ascontiguousarray(array[:, idx, :]).astype(np.float32)
    out = atomic_save_array(sliced, out_root / f"{name}.npy")
    out["path"] = f"{name}.npy"
    return out


# ---------------------------------------------------------------------------
# zero_cal folds (prepared_cache_v4/openbmi_mi/formal_m5_0db_cache_v1)
# ---------------------------------------------------------------------------

def _build_fold_cache(args) -> None:
    from tasks.openbmi_mi.loader import CHANNEL_NAMES
    idx = _indices(CHANNEL_NAMES)
    src_root = args.zero_src
    dst_root = args.zero_dst
    arrays_of_interest = (
        "fit_clean", "fit_labels", "fit_trial_uid",
        "validation_clean", "validation_labels", "validation_trial_uid",
        "test_clean", "test_labels", "test_trial_uid",
    )
    folds = list(range(5)) if args.folds is None else args.folds
    for fold in folds:
        fold_dir = src_root / "folds" / f"fold_{fold}"
        manifest = json.load(open(fold_dir / "manifest.json", encoding="utf-8"))
        if manifest.get("status") != "data_complete":
            raise RuntimeError(f"Incomplete source fold: {fold_dir}")
        out_fold = dst_root / "folds" / f"fold_{fold}"
        out_fold.mkdir(parents=True, exist_ok=True)
        new_arrays: Dict[str, Any] = {}
        for name in arrays_of_interest:
            if name.endswith("_clean"):
                new_arrays[name] = _slice_record(
                    fold_dir, manifest["arrays"][name], idx, out_fold, name,
                )
            else:
                array = load_array(
                    fold_dir, manifest["arrays"][name], verify_hash=False,
                )
                out = atomic_save_array(
                    np.asarray(array), out_fold / f"{name}.npy",
                )
                out["path"] = f"{name}.npy"
                new_arrays[name] = out
        new_manifest = {
            "schema_version": manifest.get("schema_version"),
            "pipeline_revision": manifest.get("pipeline_revision"),
            "montage_revision": MONTAGE_REVISION,
            "channels": SM20_CHANNELS,
            "channel_indices": idx.tolist(),
            "source_fold_content_sha256": manifest["fold_content_sha256"],
            "source_manifest_sha256": sha256_array(
                np.frombuffer(
                    json.dumps(manifest, sort_keys=True).encode("utf-8"),
                    dtype=np.uint8,
                )
            ) if False else None,
            "task": manifest.get("task"),
            "plan": manifest.get("plan"),
            "noise_types": manifest.get("noise_types", []),
            "snr_levels": manifest.get("snr_levels", []),
            "arrays": new_arrays,
            "status": "data_complete",
            "created_at": datetime.now().isoformat(),
        }
        atomic_json_dump(new_manifest, out_fold / "manifest.json")
        print(f"fold_{fold}: sliced 62->20ch "
              f"({', '.join(map(str, new_arrays['fit_clean']['shape']))})",
              flush=True)


# ---------------------------------------------------------------------------
# cross_session subjects (prepared_cache_clean_cross_session_v1)
# ---------------------------------------------------------------------------

def _build_subject_cache(args) -> None:
    from tasks.openbmi_mi.loader import CHANNEL_NAMES
    idx = _indices(CHANNEL_NAMES)
    src_root = args.cs_src
    dst_root = args.cs_dst
    subjects = args.subjects
    if subjects is None:
        subjects = sorted(
            p.name for p in src_root.glob("S*") if p.is_dir()
        )
    for subject in subjects:
        src_dir = src_root / subject
        manifest = json.load(open(src_dir / "manifest.json", encoding="utf-8"))
        out_dir = dst_root / subject
        out_dir.mkdir(parents=True, exist_ok=True)
        new_arrays: Dict[str, Any] = {}
        for name in ("session1_clean", "session2_clean"):
            new_arrays[name] = _slice_record(
                src_dir, manifest["arrays"][name], idx, out_dir, name,
            )
        for name in ("session1_labels", "session1_uid",
                     "session2_labels", "session2_uid"):
            array = load_array(src_dir, manifest["arrays"][name],
                               verify_hash=False)
            out = atomic_save_array(np.asarray(array),
                                    out_dir / f"{name}.npy")
            out["path"] = f"{name}.npy"
            new_arrays[name] = out
        new_manifest = {
            "montage_revision": MONTAGE_REVISION,
            "channels": SM20_CHANNELS,
            "channel_indices": idx.tolist(),
            "identity": manifest.get("identity"),
            "joint_contract_sha256": joint_record_hash(
                new_arrays,
                ("session1_clean", "session1_labels", "session1_uid",
                 "session2_clean", "session2_labels", "session2_uid"),
            ),
            "arrays": new_arrays,
            "sources": manifest.get("sources", []),
            "status": "complete",
            "created_at": datetime.now().isoformat(),
        }
        atomic_json_dump(new_manifest, out_dir / "manifest.json")
        print(f"subject {subject}: sliced 62->20ch", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("folds", "subjects"),
                        required=True)
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument(
        "--zero-src", type=Path,
        default=Path("prepared_cache_v4/openbmi_mi/formal_m5_0db_cache_v1"),
    )
    parser.add_argument(
        "--zero-dst", type=Path,
        default=Path("prepared_cache_v4/openbmi_mi/sm20_m5_0db_cache_v1"),
    )
    parser.add_argument(
        "--cs-src", type=Path,
        default=Path("prepared_cache_clean_cross_session_v1"),
    )
    parser.add_argument(
        "--cs-dst", type=Path,
        default=Path("prepared_cache_clean_cross_session_sm20"),
    )
    args = parser.parse_args()
    if args.stage == "folds":
        _build_fold_cache(args)
    else:
        _build_subject_cache(args)


if __name__ == "__main__":
    main()
