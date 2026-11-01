#!/usr/bin/env python3
"""Read-only independent Zarr-to-cache waveform parity for FACED development."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import zarr
from scipy.signal import butter, resample_poly, sosfiltfilt
from zarr.storage import FsspecStore


EXCLUDED = {"A1", "A2", "HEOR", "HEOL"}
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
ABS_TOL_UV = 0.005
REL_RMS_TOL = 0.001


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def comparison(actual: np.ndarray, expected: np.ndarray) -> dict:
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        return {"pass": False, "actual_shape": list(actual.shape),
                "expected_shape": list(expected.shape), "finite": False}
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    max_abs = float(np.max(np.abs(delta)))
    rms_delta = float(np.sqrt(np.mean(delta ** 2)))
    rms_expected = float(np.sqrt(np.mean(expected.astype(np.float64) ** 2)))
    relative = rms_delta / max(rms_expected, 1e-12)
    return {"actual_shape": list(actual.shape), "max_abs_difference_uv": max_abs,
            "rms_difference_uv": rms_delta, "reference_rms_uv": rms_expected,
            "relative_rms_difference": relative,
            "pass": bool(max_abs <= ABS_TOL_UV and relative <= REL_RMS_TOL)}


def audit_subject(sid: str, cache_root: Path) -> dict:
    cache_path = cache_root / f"{sid}.npz"
    manifest_path = cache_root / f"{sid}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("subject") != sid or manifest.get("status") != "complete":
        raise ValueError("subject/status manifest mismatch")
    if manifest.get("window_mode") != "late32" or not manifest.get("edge_quality_gate_pass"):
        raise ValueError("unexpected corrected-cache stage")
    if sha256(cache_path) != manifest.get("cache_sha256"):
        raise ValueError("cache byte hash mismatch")
    windows = manifest["video_windows"]
    if len(windows) != 28 or {int(w["video_index"]) for w in windows} != set(range(1, 29)):
        raise ValueError("unexpected video windows")

    store = FsspecStore.from_url(
        manifest["zarr_uri"],
        storage_options={"anon": True, "client_kwargs": {"region_name": "us-east-2"}},
    )
    group = zarr.open_group(store=store, mode="r", zarr_format=3)[manifest["group"]]
    array = group["0"]
    if array.shape[0] != 32 or float(group.attrs["rate"]) != 250.0:
        raise ValueError("Zarr geometry/rate mismatch")
    source_rows = list(group.attrs["channels"])
    source_names = [row["label"] for row in source_rows]
    if any(row["unit"] != "µV" for row in source_rows):
        raise ValueError("Zarr physical unit mismatch")
    select = [i for i, name in enumerate(source_names) if name not in EXCLUDED]
    canonical = tuple(ALIASES.get(source_names[i], source_names[i]) for i in select)
    if len(select) != 30 or canonical != tuple(manifest["scalp_channels"]):
        raise ValueError("scalp channel selection/order mismatch")
    scale = np.asarray(array.attrs["scale"], dtype=np.float64)
    offset = np.asarray(array.attrs["offset"], dtype=np.float64)
    if scale.shape != (32,) or offset.shape != (32,):
        raise ValueError("Zarr digital scale/offset mismatch")
    sos250 = butter(3, [1 / 125, 45 / 125], btype="band", output="sos")
    sos128 = butter(3, [1 / 64, 45 / 64], btype="band", output="sos")
    expected_raw = []
    for window in windows:
        start = int(window["zarr_start_sample_250hz"])
        digital = np.asarray(array[:, start:start + 8000])
        if digital.shape != (32, 8000):
            raise ValueError("Zarr video slice shape mismatch")
        physical = digital.astype(np.float64) * scale[:, None] + offset[:, None]
        filtered = sosfiltfilt(sos250, physical[select], axis=-1)
        referenced = filtered - filtered.mean(axis=0, keepdims=True)
        downsampled = resample_poly(referenced, 64, 125, axis=-1).astype(np.float32)
        expected_raw.append(downsampled)
    expected_raw = np.stack(expected_raw)
    expected_clean = sosfiltfilt(sos128, expected_raw, axis=-1).astype(np.float32)
    expected_clean = expected_clean.reshape(28, 30, 8, 512).transpose(0, 2, 1, 3)
    with np.load(cache_path, allow_pickle=False) as cache:
        actual_raw = np.asarray(cache["raw_resampled_uv"])
        actual_clean = np.asarray(cache["clean_segments_uv"])
        cache_channels = tuple(str(x) for x in cache["channels"])
    if cache_channels != canonical:
        raise ValueError("cache channel list mismatch")
    raw_result = comparison(actual_raw, expected_raw)
    clean_result = comparison(actual_clean, expected_clean)
    return {"subject": sid, "source_uri": manifest["zarr_uri"],
            "source_group": manifest["group"], "source_window_count": len(windows),
            "cache_sha256": sha256(cache_path), "raw_resampled": raw_result,
            "clean_segments": clean_result,
            "pass": bool(raw_result["pass"] and clean_result["pass"])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--subject", help="one allocated development subject, for parallel jobs")
    args = parser.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = list(allocation["development_subjects"])
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise ValueError("expected exactly 20 unique development subjects")
    if args.subject is not None and args.subject not in subjects:
        raise ValueError("requested subject is not in development allocation")
    chosen = [args.subject] if args.subject else subjects
    rows = []
    for sid in chosen:
        try:
            row = audit_subject(sid, args.cache_root)
        except Exception as exc:
            row = {"subject": sid, "pass": False, "error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
        print(f"[full-wave-parity] {sid} pass={row['pass']}", flush=True)
    result = {"plan_id": "emotion_faced_v1_full_development_waveform_parity_20260927",
              "scope": "FACED allocated development only", "subjects": chosen,
              "absolute_tolerance_uv": ABS_TOL_UV, "relative_rms_tolerance": REL_RMS_TOL,
              "rows": rows, "all_pass": all(row["pass"] for row in rows),
              "confirmation_access": False, "reserve_access": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
