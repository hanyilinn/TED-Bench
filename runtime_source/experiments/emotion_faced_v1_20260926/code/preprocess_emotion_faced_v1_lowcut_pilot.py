#!/usr/bin/env python3
"""FACED development pilot: change only the corrected carrier's passband."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

import preprocess_emotion_faced_v1_zarr_pilot as previous


AMENDMENT = "emotion_faced_v1_lowcut_pilot_20260926"
PILOT = {"sub-000", "sub-001", "sub-041"}
SOS_250 = butter(3, [0.5 / 125, 47 / 125], btype="band", output="sos")
SOS_128 = butter(3, [0.5 / 64, 47 / 64], btype="band", output="sos")


def lowcut_resample(data, up, down, axis=-1):
    if data.shape != (30, 8000) or (up, down, axis) != (64, 125, -1):
        raise RuntimeError("unexpected low-cut input geometry")
    filtered = sosfiltfilt(SOS_250, data.astype(np.float64), axis=-1)
    return resample_poly(filtered, up, down, axis=axis)


def lowcut_butter(order, bounds, btype, output):
    if (order != 3 or list(bounds) != [1.0 / 64.0, 45.0 / 64.0]
            or btype != "band" or output != "sos"):
        raise RuntimeError("unexpected downstream FACED filter specification")
    return SOS_128


def quality_stats(segments):
    full = segments.transpose(0, 2, 1, 3).reshape(28, 30, 4096).astype(np.float64)
    center = np.sqrt(np.mean(full[..., 128:-128] ** 2, axis=(1, 2)))
    initial = np.sqrt(np.mean(full[..., :128] ** 2, axis=(1, 2)))
    final = np.sqrt(np.mean(full[..., -128:] ** 2, axis=(1, 2)))
    a = initial / np.maximum(center, 1e-12)
    b = final / np.maximum(center, 1e-12)
    return {
        "initial_median": float(np.median(a)), "initial_max": float(np.max(a)),
        "final_median": float(np.median(b)), "final_max": float(np.max(b)),
        "initial_per_trial": a.tolist(), "final_per_trial": b.tolist(),
        "clean_rms_uv": float(np.sqrt(np.mean(full ** 2))),
    }


def run(args):
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    development = set(allocation["development_subjects"])
    if len(development) != 20 or not PILOT <= development or args.subject not in PILOT:
        raise RuntimeError("subject outside frozen low-cut pilot")
    corrected_path = args.corrected_root / f"{args.subject}.npz"
    corrected_manifest = json.loads((args.corrected_root / f"{args.subject}.json").read_text(encoding="utf-8"))
    if (corrected_manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or corrected_manifest.get("edge_quality_gate_pass") is not True):
        raise RuntimeError("parent corrected-cache gate failed")
    target = args.output_root / f"{args.subject}.npz"
    manifest_path = args.output_root / f"{args.subject}.json"
    if target.exists() and manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (saved.get("status") == "complete" and saved.get("amendment_id") == AMENDMENT
                and saved.get("cache_sha256") == previous.sha256(target)):
            print(f"[lowcut] skip {args.subject}", flush=True)
            return
    index = json.loads(args.zarr_index.read_text(encoding="utf-8"))
    original_resample = previous.resample_poly
    original_butter = previous.butter
    previous.resample_poly = lowcut_resample
    previous.butter = lowcut_butter
    metadata_root = args.pilot_metadata_root
    call_args = argparse.Namespace(metadata_root=metadata_root,
                                   zarr_index=args.zarr_index,
                                   output_root=args.output_root,
                                   window="late32")
    try:
        previous.process_subject(call_args, index, args.subject)
    finally:
        previous.resample_poly = original_resample
        previous.butter = original_butter
    with np.load(corrected_path, allow_pickle=False) as data:
        control = {key: np.asarray(data[key]) for key in
                   ("labels_V", "labels_A", "ratings_V", "ratings_A", "channels")}
        corrected = np.asarray(data["clean_segments_uv"], dtype=np.float32)
    with np.load(target, allow_pickle=False) as data:
        candidate = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        for key, reference in control.items():
            if not np.array_equal(np.asarray(data[key]), reference):
                raise RuntimeError(f"low-cut metadata mismatch: {key}")
    if candidate.shape != (28, 8, 30, 512) or not np.isfinite(candidate).all():
        raise RuntimeError("invalid low-cut signal geometry or finiteness")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    old_windows = corrected_manifest["video_windows"]
    new_windows = manifest["video_windows"]
    if len(old_windows) != 28 or len(new_windows) != 28:
        raise RuntimeError("invalid low-cut video count")
    for old, new in zip(old_windows, new_windows):
        if (old["video_index"] != new["video_index"] or
                old["zarr_start_sample_250hz"] != new["zarr_start_sample_250hz"]):
            raise RuntimeError("low-cut source sample mismatch")
    quality = quality_stats(candidate)
    passed = all(quality[key] <= bound for key, bound in
                 (("initial_median", 5), ("final_median", 5),
                  ("initial_max", 20), ("final_max", 20),
                  ("clean_rms_uv", 100)))
    manifest.update({
        "amendment_id": AMENDMENT,
        "status": "complete" if passed else "quality_failed",
        "filter_order": "0.5-47Hz at 250Hz, average reference, polyphase 250-to-128Hz, 0.5-47Hz at 128Hz",
        "parent_corrected_cache_sha256": previous.sha256(corrected_path),
        "same_labels_ratings_video_order_and_source_samples": True,
        "quality": quality,
        "corrected_1_45_quality": quality_stats(corrected),
        "edge_quality_gate_pass": passed,
        "source_code": "preprocess_emotion_faced_v1_lowcut_pilot.py",
    })
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    print(f"[lowcut] {args.subject} quality_pass={passed} stats={quality}", flush=True)
    if not passed:
        raise RuntimeError("low-cut signal quality gate failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-metadata-root", type=Path, required=True)
    p.add_argument("--zarr-index", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--corrected-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", required=True)
    run(p.parse_args())
