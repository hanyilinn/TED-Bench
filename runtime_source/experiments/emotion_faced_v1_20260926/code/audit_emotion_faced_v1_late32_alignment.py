#!/usr/bin/env python3
"""Audit that FACED late32 changes only the video window, not labels/montage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--early-root", type=Path, required=True)
    p.add_argument("--late-root", type=Path, required=True)
    p.add_argument("--subjects", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = {}
    for sid in args.subjects:
        early = json.loads((args.early_root / f"{sid}.json").read_text(encoding="utf-8"))
        late = json.loads((args.late_root / f"{sid}.json").read_text(encoding="utf-8"))
        if late.get("window_mode") != "late32":
            raise RuntimeError(f"late-window mode missing for {sid}")
        for field in ("subject", "source_rate_hz", "zarr_rate_hz", "event_sample_rate_hz",
                      "scalp_channels", "label_counts", "events_tsv_sha256",
                      "channels_tsv_sha256", "zarr_index_sha256"):
            if early[field] != late[field]:
                raise RuntimeError(f"unexpected early/late metadata difference: {sid} {field}")
        if len(early["video_windows"]) != 28 or len(late["video_windows"]) != 28:
            raise RuntimeError(f"incomplete video-window metadata: {sid}")
        windows = []
        for a, b in zip(early["video_windows"], late["video_windows"]):
            if a["video_index"] != b["video_index"] or a["duration_seconds"] != b["duration_seconds"]:
                raise RuntimeError(f"video mapping changed: {sid}")
            early_start = a["zarr_start_sample_250hz"]
            late_start = b["zarr_start_sample_250hz"]
            if late_start < early_start or b["window_relative_stop_seconds"] > b["duration_seconds"] + 0.01:
                raise RuntimeError(f"invalid late32 timing: {sid}")
            windows.append({"video_index": a["video_index"],
                            "duration_seconds": a["duration_seconds"],
                            "late_minus_early_seconds": (late_start - early_start) / 250.0})
        rows[sid] = {"n_trials": len(windows),
                     "n_shifted_trials": sum(r["late_minus_early_seconds"] > 0.01 for r in windows),
                     "mean_shift_seconds": float(np.mean([r["late_minus_early_seconds"] for r in windows])),
                     "min_shift_seconds": float(min(r["late_minus_early_seconds"] for r in windows)),
                     "max_shift_seconds": float(max(r["late_minus_early_seconds"] for r in windows)),
                     "windows": windows}
    payload = {"stage": "FACED development technical alignment audit",
               "subjects": list(args.subjects), "rows": rows,
               "all_label_and_montage_hashes_identical": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for sid, row in rows.items():
        print(f"[late32-audit] {sid} shifted={row['n_shifted_trials']}/28 "
              f"mean_shift={row['mean_shift_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
