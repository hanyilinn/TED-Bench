#!/usr/bin/env python3
"""Aggregate all allocated FACED development waveform-parity rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--row-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = list(allocation["development_subjects"])
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise ValueError("expected 20 unique development subjects")
    rows = []
    for sid in subjects:
        payload = json.loads((args.row_root / f"{sid}.json").read_text(encoding="utf-8"))
        if payload.get("subjects") != [sid] or payload.get("confirmation_access") is not False:
            raise ValueError(f"unexpected scope in {sid} row")
        if payload.get("reserve_access") is not False or len(payload.get("rows", [])) != 1:
            raise ValueError(f"unexpected row count or reserve access in {sid} row")
        row = payload["rows"][0]
        if row.get("subject") != sid:
            raise ValueError(f"subject mismatch in {sid} row")
        rows.append(row)
    passed = all(row.get("pass") is True for row in rows)
    measured = [row for row in rows if "raw_resampled" in row and "clean_segments" in row]
    raw_max = max((row["raw_resampled"].get("max_abs_difference_uv", 0.0)
                   for row in measured), default=None)
    clean_max = max((row["clean_segments"].get("max_abs_difference_uv", 0.0)
                     for row in measured), default=None)
    result = {"plan_id": "emotion_faced_v1_full_development_waveform_parity_20260927",
              "stage": "read-only independent full-development Zarr-to-cache technical audit",
              "subjects": subjects, "subject_count": len(subjects),
              "video_windows_checked": len(subjects) * 28,
              "absolute_tolerance_uv": 0.005, "relative_rms_tolerance": 0.001,
              "max_raw_absolute_difference_uv": raw_max,
              "max_clean_absolute_difference_uv": clean_max,
              "rows": rows, "all_pass": passed,
              "confirmation_access": False, "reserve_access": False,
              "model_training": False}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[full-wave-parity] subjects={len(rows)} windows={len(rows)*28} all_pass={passed}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
