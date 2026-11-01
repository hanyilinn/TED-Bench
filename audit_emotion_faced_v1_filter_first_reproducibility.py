#!/usr/bin/env python3
"""Independent raw32-to-corrected-cache waveform parity on fixed FACED pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


PILOT = ("sub-000", "sub-001", "sub-041")
NONSCALP = {"A1", "A2", "HEOR", "HEOL"}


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
        independently_raw128 = resample_poly(referenced, 64, 125,
                                              axis=-1).astype(np.float32)
        independently_clean = sosfiltfilt(sos128, independently_raw128,
                                           axis=-1).astype(np.float32)
        independently_segments = independently_clean.reshape(28, 30, 8, 512).transpose(
            0, 2, 1, 3)
        raw_error = float(np.max(np.abs(independently_raw128 - raw128)))
        clean_error = float(np.max(np.abs(independently_segments - clean)))
        row = {"subject": sid, "raw128_max_abs_difference_uv": raw_error,
               "clean_max_abs_difference_uv": clean_error,
               "pass_atol_1e_3_uv": max(raw_error, clean_error) <= 1e-3}
        rows.append(row)
        print(f"[filter-parity] {sid} raw={raw_error:.6g} clean={clean_error:.6g}",
              flush=True)
    passed = all(x["pass_atol_1e_3_uv"] for x in rows)
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = {"stage": "independent raw32-to-filter-first waveform parity",
               "subjects": list(PILOT), "rows": rows,
               "all_pass": passed, "confirmation_access": False}
    (args.output_root / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not passed:
        raise RuntimeError("independent filter-first reconstruction mismatch")


if __name__ == "__main__":
    main()
