#!/usr/bin/env python3
"""Independently check completeness and arithmetic of the copied waveform audit JSON."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    content = args.summary.read_bytes()
    result = json.loads(content)
    rows = result["rows"]
    expected_pairs = {(subject, endpoint) for subject in range(32) for endpoint in ("V", "A")}
    observed_pairs = {(row["subject_index"], row["endpoint"]) for row in rows}
    expected_points_per_pair = 40 * 15 * 28 * 512
    checks = {
        "64_unique_pairs": len(rows) == 64 and observed_pairs == expected_pairs,
        "shape_and_dtype": all(
            row["source_data_shape"] == [40, 40, 8064]
            and row["hdf_data_shape"] == [40, 15, 1, 28, 512]
            and row["hdf_data_dtype"] == "float64"
            for row in rows
        ),
        "finite": all(row["expected_finite"] and row["observed_finite"] for row in rows),
        "all_points_accounted": (
            all(row["compared_points"] == expected_points_per_pair for row in rows)
            and sum(row["compared_points"] for row in rows) == result["total_compared_points"]
            == 64 * expected_points_per_pair
        ),
        "zero_pointwise_difference": (
            all(row["mismatched_points_above_tolerance"] == 0 for row in rows)
            and all(row["max_abs_error_microvolts"] == 0.0 for row in rows)
            and result["total_mismatched_points_above_tolerance"] == 0
        ),
        "source_hash_stable": result["script_sha256_before"] == result["script_sha256_after"]
        == "e848756e6a25b0d2b8ce82be6c3b8f359ae6450164fe8d6f4f6f9a81c6e01e33",
        "summary_gate": result["all_pass"] is True and result["read_only_source"] is True,
    }
    print(json.dumps({
        "summary_sha256": hashlib.sha256(content).hexdigest(),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
