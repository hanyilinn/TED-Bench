#!/usr/bin/env python3
"""Quantization-aware independent FACED filter-first parity, retaining v1 fail."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from audit_emotion_faced_v1_filter_first_reproducibility import PILOT, NONSCALP


def error_metrics(candidate, reference):
    diff = candidate.astype(np.float64) - reference.astype(np.float64)
    max_abs = float(np.max(np.abs(diff)))
    rms_error = float(np.sqrt(np.mean(diff ** 2)))
    rms_reference = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
    relative_rms = rms_error / max(rms_reference, 1e-12)
    return {"max_abs_difference_uv": max_abs,
            "rms_difference_uv": rms_error,
            "reference_rms_uv": rms_reference,
            "relative_rms_difference": relative_rms,
            "pass": max_abs <= 0.005 and relative_rms <= 0.001}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw32-root", type=Path, required=True)
    p.add_argument("--corrected-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    sos250 = butter(3, [1 / 125, 45 / 125], btype="band", output="sos")
    sos128 = butter(3, [1 / 64, 45 / 64], btype="band", output="sos")
    rows = []
    for sid in PILOT:
        manifest = json.loads((args.corrected_root / f"{sid}.json")
                              .read_text(encoding="utf-8"))
        if manifest.get("status") != "complete" or not manifest.get("edge_quality_gate_pass"):
            raise RuntimeError(f"corrected pilot cache incomplete: {sid}")
        with np.load(args.raw32_root / f"{sid}.npz", allow_pickle=False) as source:
            raw32 = np.asarray(source["raw_250hz_uv"], dtype=np.float64)
            channels = tuple(str(x) for x in source["canonical_channels"])
        with np.load(args.corrected_root / f"{sid}.npz", allow_pickle=False) as cache:
            raw128 = np.asarray(cache["raw_resampled_uv"], dtype=np.float32)
            clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
            target_channels = tuple(str(x) for x in cache["channels"])
        scalp_idx = [i for i, ch in enumerate(channels) if ch not in NONSCALP]
        if tuple(channels[i] for i in scalp_idx) != target_channels:
            raise RuntimeError("scalp channel order mismatch")
        filtered = sosfiltfilt(sos250, raw32[:, scalp_idx, :], axis=-1)
        referenced = filtered - filtered.mean(axis=1, keepdims=True)
        independent_raw128 = resample_poly(referenced, 64, 125,
                                           axis=-1).astype(np.float32)
        independent_clean = sosfiltfilt(sos128, independent_raw128,
                                        axis=-1).astype(np.float32)
        independent_segments = independent_clean.reshape(28, 30, 8, 512).transpose(
            0, 2, 1, 3)
        raw_metrics = error_metrics(independent_raw128, raw128)
        clean_metrics = error_metrics(independent_segments, clean)
        row = {"subject": sid, "raw128": raw_metrics, "clean": clean_metrics,
               "pass": raw_metrics["pass"] and clean_metrics["pass"]}
        rows.append(row)
        print(f"[filter-parity-v2] {sid} raw_max={raw_metrics['max_abs_difference_uv']:.6g} "
              f"clean_max={clean_metrics['max_abs_difference_uv']:.6g} "
              f"clean_relrms={clean_metrics['relative_rms_difference']:.6g} "
              f"pass={row['pass']}", flush=True)
    passed = all(row["pass"] for row in rows)
    args.output_root.mkdir(parents=True, exist_ok=True)
    result = {"amendment_id": "emotion_faced_v1_filter_first_parity_tolerance_20260926",
              "stage": "quantization-aware independent raw32-to-corrected-cache parity",
              "parent_v1_atol_0_001_result": "FAIL retained",
              "absolute_tolerance_uv": 0.005,
              "relative_rms_tolerance": 0.001,
              "subjects": list(PILOT), "rows": rows,
              "all_pass": passed, "confirmation_access": False}
    (args.output_root / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not passed:
        raise RuntimeError("quantization-aware waveform parity failed")


if __name__ == "__main__":
    main()
