#!/usr/bin/env python3
"""Label-blind audit of resample/filter order on fixed FACED raw32 pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


PILOT = ("sub-000", "sub-001", "sub-041")
NONSCALP = {"A1", "A2", "HEOR", "HEOL"}


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def trial_edge_summary(data):
    if data.shape != (28, 30, 4096):
        raise RuntimeError("unexpected 128-Hz trial geometry")
    edge = np.sqrt(np.mean(np.square(data[..., :128], dtype=np.float64),
                           axis=(1, 2)))
    center = np.sqrt(np.mean(np.square(data[..., 128:-128], dtype=np.float64),
                             axis=(1, 2)))
    tail = np.sqrt(np.mean(np.square(data[..., -128:], dtype=np.float64),
                           axis=(1, 2)))
    return {"overall_rms_uv": rms(data),
            "median_initial_1s_rms_uv": float(np.median(edge)),
            "median_central_30s_rms_uv": float(np.median(center)),
            "median_final_1s_rms_uv": float(np.median(tail)),
            "median_initial_to_center_ratio": float(np.median(edge / center)),
            "median_final_to_center_ratio": float(np.median(tail / center)),
            "max_initial_to_center_ratio": float(np.max(edge / center)),
            "max_final_to_center_ratio": float(np.max(tail / center)),
            "trial_initial_to_center_ratios": (edge / center).tolist(),
            "trial_final_to_center_ratios": (tail / center).tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw32-root", type=Path, required=True)
    p.add_argument("--late32-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    rows = []
    sos = butter(3, [1 / 125, 45 / 125], btype="band", output="sos")
    for sid in PILOT:
        source_meta = json.loads((args.raw32_root / f"{sid}.json")
                                 .read_text(encoding="utf-8"))
        old_meta = json.loads((args.late32_root / f"{sid}.json")
                              .read_text(encoding="utf-8"))
        if (not source_meta["aligned_to_prior_late32_cache"] or
                old_meta["window_mode"] != "late32"):
            raise RuntimeError(f"unaligned {sid}")
        with np.load(args.raw32_root / f"{sid}.npz", allow_pickle=False) as data:
            raw = np.asarray(data["raw_250hz_uv"], dtype=np.float64)
            channels = tuple(str(x) for x in data["canonical_channels"])
            labels = {e: np.asarray(data[f"labels_{e}"]) for e in ("V", "A")}
        with np.load(args.late32_root / f"{sid}.npz", allow_pickle=False) as data:
            old_segments = np.asarray(data["clean_segments_uv"], dtype=np.float64)
            old_labels = {e: np.asarray(data[f"labels_{e}"]) for e in ("V", "A")}
        if any(not np.array_equal(labels[e], old_labels[e]) for e in ("V", "A")):
            raise RuntimeError(f"label mismatch {sid}")
        if old_segments.shape != (28, 8, 30, 512) or raw.shape != (28, 32, 8000):
            raise RuntimeError(f"geometry mismatch {sid}")
        scalp_idx = [i for i, name in enumerate(channels) if name not in NONSCALP]
        if len(scalp_idx) != 30:
            raise RuntimeError(f"30 scalp channels expected: {sid}")
        old = old_segments.transpose(0, 2, 1, 3).reshape(28, 30, 4096)
        prefiltered = sosfiltfilt(sos, raw, axis=-1)
        scalp = prefiltered[:, scalp_idx, :]
        scalp = scalp - scalp.mean(axis=1, keepdims=True)
        new = resample_poly(scalp, 64, 125, axis=-1)
        if new.shape != old.shape or not np.isfinite(new).all():
            raise RuntimeError(f"invalid filter-first reconstruction: {sid}")
        old_stats = trial_edge_summary(old)
        new_stats = trial_edge_summary(new)
        rows.append({"subject": sid, "n_trials": 28,
                     "source_raw32_aligned": True,
                     "original_resample_then_filter": old_stats,
                     "candidate_filter_then_resample": new_stats,
                     "global_rms_candidate_over_original":
                     new_stats["overall_rms_uv"] / old_stats["overall_rms_uv"],
                     "center_rms_candidate_over_original":
                     new_stats["median_central_30s_rms_uv"] /
                     old_stats["median_central_30s_rms_uv"]})
        print(f"[filter-order] {sid} old={old_stats['overall_rms_uv']:.3f} "
              f"new={new_stats['overall_rms_uv']:.3f} "
              f"edge_ratio_old={old_stats['median_initial_to_center_ratio']:.2f} "
              f"edge_ratio_new={new_stats['median_initial_to_center_ratio']:.2f}",
              flush=True)
    result = {"stage": "label-blind technical filter/resample order audit",
              "subjects": list(PILOT), "subject_rows": rows,
              "confirmation_access": False,
              "interpretation_limit": "Signal geometry audit only; no decoder or denoising outcome."}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED filter-order signal audit", "",
             "Only the three preallocated development pilot recordings. No model, "
             "rating outcome, or confirmation EEG used to select an order.", "",
             "| Subject | Old RMS (µV) | Filter-first RMS (µV) | Old initial/center | Filter-first initial/center |",
             "|---|---:|---:|---:|---:|"]
    for row in rows:
        old = row["original_resample_then_filter"]
        new = row["candidate_filter_then_resample"]
        lines.append(f"| {row['subject']} | {old['overall_rms_uv']:.2f} | "
                     f"{new['overall_rms_uv']:.2f} | "
                     f"{old['median_initial_to_center_ratio']:.2f} | "
                     f"{new['median_initial_to_center_ratio']:.2f} |")
    lines.extend(["", "A large old edge ratio with much lower filter-first ratio "
                  "would support a boundary-transient hypothesis; RMS reduction alone "
                  "does not prove better decoding.", ""])
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
