#!/usr/bin/env python3
"""Recompute FACED author-rating joins and preserve initial float-equality failure."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


DEVELOPMENT = {
    "sub-000", "sub-001", "sub-006", "sub-041", "sub-044", "sub-051",
    "sub-053", "sub-055", "sub-057", "sub-070", "sub-071", "sub-088",
    "sub-089", "sub-091", "sub-093", "sub-099", "sub-100", "sub-108",
    "sub-115", "sub-119",
}


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--corrected", type=Path, required=True)
    args = p.parse_args()
    initial = json.loads(args.initial.read_text(encoding="utf-8"))
    corrected = json.loads(args.corrected.read_text(encoding="utf-8"))
    original_rows = {row["subject"]: row for row in initial["rows"]}
    rows = {row["subject"]: row for row in corrected["rows"]}
    all_joins = []
    same_inputs = True
    all_video_sets = True
    for sid in DEVELOPMENT:
        row = rows[sid]
        prior = original_rows[sid]
        for key in ("author_file_sha256", "events_sha256", "cache_sha256"):
            same_inputs &= row[key] == prior[key]
        joins = row["joins"]
        all_video_sets &= len(joins) == 56 and {j["video_id"] for j in joins} == set(range(1, 29))
        prior_joins = {(j["video_id"], j["endpoint"]): j for j in prior["joins"]}
        for joined in joins:
            old = prior_joins[(joined["video_id"], joined["endpoint"])]
            same_inputs &= all(joined[key] == old[key] for key in
                               ("author", "bids", "cache", "cache_label"))
        all_joins.extend(joins)
    exact_bids = sum(j["author"] == j["bids"] for j in all_joins)
    exact_cache = sum(j["author"] == j["cache"] for j in all_joins)
    serialized_cache = sum(f32(j["author"]) == j["cache"] for j in all_joins)
    labels = sum(int(j["author"] >= 3.5) == j["cache_label"] for j in all_joins)
    checks = {
        "frozen_20_development_only": len(rows) == 20 and set(rows) == DEVELOPMENT and
            set(original_rows) == DEVELOPMENT and set(corrected["subjects"]) == DEVELOPMENT,
        "all_560_video_ids_and_1120_endpoint_joins": all_video_sets and len(all_joins) == 1120,
        "first_failure_preserved": initial["all_pass"] is False and
            initial["author_cache_matches"] == exact_cache == 79,
        "same_author_bids_cache_files_and_values": same_inputs,
        "author_bids_exact_1120": exact_bids == corrected["author_bids_matches"] == 1120,
        "author_cache_float32_exact_1120": serialized_cache ==
            corrected["author_cache_float32_matches"] == 1120,
        "labels_exact_1120": labels == corrected["label_matches"] == 1120,
        "no_confirmation_reserve_or_training": corrected.get("confirmation_access") is False and
            corrected.get("reserve_access") is False and corrected.get("model_training") is False,
        "corrected_gate": corrected.get("comparison_mode") == "float32_serialization" and
            corrected.get("all_pass") is True,
    }
    print(json.dumps({"counts": {"author_bids_exact": exact_bids,
                                 "author_cache_double_exact": exact_cache,
                                 "author_cache_float32_exact": serialized_cache,
                                 "original_derived_labels_exact": labels},
                      "checks": checks, "all_checks_pass": all(checks.values())}, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
