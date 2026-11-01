#!/usr/bin/env python3
"""Correct FACED late32 resampling edge transients without changing labels/splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly as scipy_resample_poly, sosfiltfilt

import preprocess_emotion_faced_v1_zarr_pilot as previous


AMENDMENT = "emotion_faced_v1_filter_first_correction_20260926"
PILOT_METADATA = {"sub-000", "sub-001", "sub-041", "sub-100"}
SOS_250 = butter(3, [1 / 125, 45 / 125], btype="band", output="sos")


def corrected_resample_poly(data, up, down, axis=-1):
    if data.shape != (30, 8000) or up != 64 or down != 125 or axis != -1:
        raise RuntimeError("unexpected FACED filter-first geometry")
    filtered = sosfiltfilt(SOS_250, data.astype(np.float64), axis=-1)
    return scipy_resample_poly(filtered, up, down, axis=axis)


def edge_stats(clean_segments):
    clean = clean_segments.transpose(0, 2, 1, 3).reshape(28, 30, 4096)
    initial = np.sqrt(np.mean(clean[..., :128].astype(np.float64) ** 2, axis=(1, 2)))
    center = np.sqrt(np.mean(clean[..., 128:-128].astype(np.float64) ** 2,
                             axis=(1, 2)))
    ratio = initial / np.maximum(center, 1e-12)
    return {"median_initial_to_center": float(np.median(ratio)),
            "max_initial_to_center": float(np.max(ratio)),
            "per_trial_initial_to_center": ratio.tolist(),
            "clean_rms_uv": float(np.sqrt(np.mean(clean.astype(np.float64) ** 2)))}


def run(args):
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    allowed = set(allocation["development_subjects"])
    if len(allowed) != 20 or args.subject not in allowed:
        raise RuntimeError("outside frozen FACED development allocation")
    metadata_root = args.pilot_metadata_root if args.subject in PILOT_METADATA \
        else args.development_metadata_root
    old_path = args.parent_root / f"{args.subject}.npz"
    old_manifest_path = args.parent_root / f"{args.subject}.json"
    old_manifest = json.loads(old_manifest_path.read_text(encoding="utf-8"))
    if old_manifest.get("window_mode") != "late32":
        raise RuntimeError("parent is not late32")
    target = args.output_root / f"{args.subject}.npz"
    manifest_path = args.output_root / f"{args.subject}.json"
    if target.exists() and manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (prior.get("status") == "complete" and
                prior.get("amendment_id") == AMENDMENT and
                prior.get("cache_sha256") == previous.sha256(target)):
            print(f"[filter-first] skip complete {args.subject}", flush=True)
            return
    with np.load(old_path, allow_pickle=False) as data:
        old_labels = {e: np.asarray(data[f"labels_{e}"]) for e in ("V", "A")}
        old_ratings = {e: np.asarray(data[f"ratings_{e}"]) for e in ("V", "A")}
        old_channels = tuple(str(x) for x in data["channels"])
        old_clean = np.asarray(data["clean_segments_uv"], dtype=np.float32)
    original_resample = previous.resample_poly
    previous.resample_poly = corrected_resample_poly
    original_args = argparse.Namespace(metadata_root=metadata_root,
                                       zarr_index=args.zarr_index,
                                       output_root=args.output_root,
                                       window="late32")
    index = json.loads(args.zarr_index.read_text(encoding="utf-8"))
    try:
        previous.process_subject(original_args, index, args.subject)
    finally:
        previous.resample_poly = original_resample
    new_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(target, allow_pickle=False) as data:
        new_raw = np.asarray(data["raw_resampled_uv"], dtype=np.float32)
        new_clean = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        new_labels = {e: np.asarray(data[f"labels_{e}"]) for e in ("V", "A")}
        new_ratings = {e: np.asarray(data[f"ratings_{e}"]) for e in ("V", "A")}
        new_channels = tuple(str(x) for x in data["channels"])
    if (new_raw.shape != (28, 30, 4096) or
            new_clean.shape != (28, 8, 30, 512) or
            not np.isfinite(new_raw).all() or not np.isfinite(new_clean).all()):
        raise RuntimeError("invalid filter-first cache dimensions or finiteness")
    if old_channels != new_channels:
        raise RuntimeError("channel list changed")
    for e in ("V", "A"):
        if (not np.array_equal(old_labels[e], new_labels[e]) or
                not np.array_equal(old_ratings[e], new_ratings[e])):
            raise RuntimeError(f"{e} labels or ratings changed")
    old_windows = old_manifest["video_windows"]
    new_windows = new_manifest["video_windows"]
    if len(old_windows) != 28 or len(new_windows) != 28:
        raise RuntimeError("window count changed")
    for old, new in zip(old_windows, new_windows):
        if (old["video_index"] != new["video_index"] or
                old["zarr_start_sample_250hz"] != new["zarr_start_sample_250hz"]):
            raise RuntimeError("video index or source sample changed")
    stats = edge_stats(new_clean)
    if (stats["median_initial_to_center"] > 5 or
            stats["max_initial_to_center"] > 20):
        raise RuntimeError(f"filter-first edge gate failed: {stats}")
    prior_stats = edge_stats(old_clean)
    new_manifest.update({
        "amendment_id": AMENDMENT, "status": "complete",
        "filter_order": "1-45Hz at 250Hz, average reference, polyphase 250-to-128Hz, 1-45Hz at 128Hz",
        "parent_late32_cache_sha256": previous.sha256(old_path),
        "same_labels_ratings_video_order_and_source_samples": True,
        "edge_quality_gate_pass": True,
        "original_edge_stats": prior_stats,
        "corrected_edge_stats": stats,
        "source_code": "preprocess_emotion_faced_v1_filter_first_development.py",
    })
    manifest_path.write_text(json.dumps(new_manifest, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    print(f"[filter-first] COMPLETE {args.subject} "
          f"old_edge={prior_stats['median_initial_to_center']:.2f} "
          f"new_edge={stats['median_initial_to_center']:.2f} "
          f"cleanRMS={stats['clean_rms_uv']:.2f}uV", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-metadata-root", type=Path, required=True)
    p.add_argument("--development-metadata-root", type=Path, required=True)
    p.add_argument("--zarr-index", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--parent-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", required=True)
    run(p.parse_args())
