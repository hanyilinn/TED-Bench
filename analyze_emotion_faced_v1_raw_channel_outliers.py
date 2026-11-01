#!/usr/bin/env python3
"""Read-only FACED late32 pilot channel-scale diagnostic before ICA retry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt


PILOT = ("sub-000", "sub-001", "sub-041")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--late-cache-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    sos = butter(3, [1 / 64, 45 / 64], btype="band", output="sos")
    payload = {}
    for sid in PILOT:
        with np.load(args.late_cache_root / f"{sid}.npz", allow_pickle=False) as cache:
            raw = np.asarray(cache["raw_resampled_uv"], dtype=np.float64)
            channels = [str(c) for c in cache["channels"]]
        if raw.shape != (28, 30, 4096) or len(channels) != 30:
            raise RuntimeError("unexpected FACED pilot cache")
        filtered = sosfiltfilt(sos, raw, axis=-1)
        rms = np.sqrt(np.mean(filtered ** 2, axis=-1))
        median_rms = np.median(rms, axis=1)
        ratio = rms / np.maximum(median_rms[:, None], 1e-9)
        trial_rows = []
        for trial in range(28):
            top = np.argsort(ratio[trial])[::-1][:5]
            trial_rows.append({
                "trial_index": trial,
                "median_channel_rms_uv": float(median_rms[trial]),
                "max_to_median_rms_ratio": float(ratio[trial, top[0]]),
                "top_channels": [
                    {"channel": channels[int(i)], "rms_uv": float(rms[trial, i]),
                     "ratio_to_trial_median": float(ratio[trial, i])}
                    for i in top],
                "channels_gt_5x_median": [channels[int(i)] for i in np.flatnonzero(ratio[trial] > 5)],
            })
        payload[sid] = {
            "trials_gt_5x_channel_rms": sum(bool(row["channels_gt_5x_median"]) for row in trial_rows),
            "max_channel_ratio": float(np.max(ratio)),
            "top_by_median_ratio": [
                {"channel": channels[i], "median_ratio": float(np.median(ratio[:, i]))}
                for i in np.argsort(np.median(ratio, axis=0))[::-1][:8]],
            "trial_rows": trial_rows,
        }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED late32 raw-channel scale diagnostic", "",
             "Read-only pilot cache inspection after the first ICA attempt yielded a one-component PCA rank at 99% explained variance. "
             "Ratios compare each filtered channel RMS with the median channel RMS in the same 32-second trial.", "",
             "| Subject | Trials with >5× channel | Largest ratio | Highest median-ratio channels |",
             "|---|---:|---:|---|"]
    for sid, row in payload.items():
        top = ", ".join(f"{x['channel']} {x['median_ratio']:.1f}×"
                        for x in row["top_by_median_ratio"][:4])
        lines.append(f"| {sid} | {row['trials_gt_5x_channel_rms']}/28 | "
                     f"{row['max_channel_ratio']:.1f}× | {top} |")
    lines.append("")
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
