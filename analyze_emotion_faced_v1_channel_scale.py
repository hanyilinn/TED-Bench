#!/usr/bin/env python3
"""Label-blind 20-person FACED corrected-cache electrode-scale diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np


PLAN_ID = "emotion_faced_v1_channel_scale_diagnostic_20260927"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dispersion(x: np.ndarray) -> dict:
    if x.shape != (30,) or not np.all(np.isfinite(x)) or np.any(x <= 0):
        raise RuntimeError("invalid channel RMS values")
    return {"min": float(np.min(x)), "max": float(np.max(x)),
            "max_over_min": float(np.max(x) / np.min(x)),
            "cv": float(np.std(x, ddof=0) / np.mean(x)),
            "median": float(np.median(x))}


def run(args: argparse.Namespace) -> None:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if (plan.get("plan_id") != PLAN_ID or plan.get("confirmation_access") is not False
            or plan.get("reserve_access") is not False or len(subjects) != 20
            or len(set(subjects)) != 20):
        raise RuntimeError("frozen plan/allocation mismatch")
    rows = []
    channel_order = None
    for sid in subjects:
        manifest_path = args.cache_root / f"{sid}.json"
        cache_path = args.cache_root / f"{sid}.npz"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
                or manifest.get("status") != "complete"
                or manifest.get("edge_quality_gate_pass") is not True):
            raise RuntimeError("corrected-cache provenance/quality failed")
        if digest(cache_path) != manifest["cache_sha256"]:
            raise RuntimeError("corrected-cache hash mismatch")
        with np.load(cache_path, allow_pickle=False) as data:
            clean = np.asarray(data["clean_segments_uv"], dtype=np.float32)
            channels = tuple(str(c) for c in data["channels"])
        if clean.shape != (28, 8, 30, 512) or not np.all(np.isfinite(clean)):
            raise RuntimeError("invalid clean waveform geometry/value")
        if len(channels) != 30 or len(set(channels)) != 30:
            raise RuntimeError("invalid channel names")
        if channel_order is None:
            channel_order = channels
        elif channels != channel_order:
            raise RuntimeError("subject montage differs")
        raw_rms = np.sqrt(np.mean(np.square(clean.astype(np.float64)), axis=(0, 1, 3)))
        mean = clean.mean(axis=(2, 3), keepdims=True, dtype=np.float64)
        std = clean.std(axis=(2, 3), keepdims=True, dtype=np.float64)
        normalized = (clean.astype(np.float64) - mean) / np.maximum(std, 1e-6)
        normalized_rms = np.sqrt(np.mean(np.square(normalized), axis=(0, 1, 3)))
        rows.append({"subject": sid, "cache_sha256": manifest["cache_sha256"],
                     "raw_uv": dispersion(raw_rms),
                     "global_segment_z": dispersion(normalized_rms),
                     "raw_channel_rms_uv": raw_rms.tolist(),
                     "global_segment_z_channel_rms": normalized_rms.tolist()})
        print(f"[channel-scale] {sid} raw ratio={rows[-1]['raw_uv']['max_over_min']:.3f} "
              f"global-z ratio={rows[-1]['global_segment_z']['max_over_min']:.3f}", flush=True)
    summary = {}
    for mode in ("raw_uv", "global_segment_z"):
        summary[mode] = {}
        for measure in ("max_over_min", "cv"):
            values = [row[mode][measure] for row in rows]
            summary[mode][measure] = {"median_subject": statistics.median(values),
                                      "min_subject": min(values),
                                      "max_subject": max(values)}
    result = {"plan_id": PLAN_ID, "n_subjects": len(rows),
              "channels": list(channel_order), "summary": summary, "rows": rows,
              "input_sha256": {"plan": digest(args.plan), "allocation": digest(args.allocation)},
              "label_access": False, "confirmation_access": False, "reserve_access": False,
              "model_training": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.output)
    print("[channel-scale] COMPLETE", summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
