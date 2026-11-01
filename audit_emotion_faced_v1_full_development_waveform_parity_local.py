#!/usr/bin/env python3
"""Independent local completeness and acceptance audit of full FACED waveform parity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


SUBJECTS = {
    "sub-000", "sub-001", "sub-006", "sub-041", "sub-044", "sub-051",
    "sub-053", "sub-055", "sub-057", "sub-070", "sub-071", "sub-088",
    "sub-089", "sub-091", "sub-093", "sub-099", "sub-100", "sub-108",
    "sub-115", "sub-119",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    args = p.parse_args()
    data = json.loads(args.summary.read_text(encoding="utf-8"))
    rows = data["rows"]
    checks = {
        "all_20_allocated_subjects": len(rows) == 20 and
            {row["subject"] for row in rows} == SUBJECTS and
            set(data["subjects"]) == SUBJECTS,
        "560_video_windows": data["video_windows_checked"] == 560 and
            all(row.get("source_window_count") == 28 for row in rows),
        "no_confirmation_or_reserve": data.get("confirmation_access") is False and
            data.get("reserve_access") is False,
        "no_model_training": data.get("model_training") is False,
        "source_is_matching_faced_subject": all(
            row.get("source_uri", "").startswith(
                f"s3://nemar/nm000112/zarr/{row['subject']}/")
            for row in rows),
        "numeric_acceptance": all(
            row.get("pass") is True and all(
                row[key].get("pass") is True and
                row[key].get("max_abs_difference_uv", float("inf")) <= 0.005 and
                row[key].get("relative_rms_difference", float("inf")) <= 0.001
                for key in ("raw_resampled", "clean_segments"))
            for row in rows),
        "overall_decision": data.get("all_pass") is True,
    }
    print(json.dumps({"checks": checks, "all_checks_pass": all(checks.values())}, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
