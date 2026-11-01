#!/usr/bin/env python3
"""Compare metadata-only FACED allocation with NEMAR conversion status."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def subject_from_path(path: str) -> str:
    match = re.search(r"sub-\d{3}", path)
    if match is None:
        raise ValueError(path)
    return match.group(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    index = json.loads(args.index.read_text(encoding="utf-8"))
    converted = {subject_from_path(item["path"]) for item in index["stores"]}
    errors = {subject_from_path(item["path"]): item for item in index["failures"]}
    if len(converted) != 90 or len(errors) != 33 or converted & set(errors):
        raise RuntimeError("unexpected index coverage")
    by_group = {}
    for name, key in (("pilot", "pilot_development_subjects"),
                      ("development", "development_subjects"),
                      ("confirmation", "confirmation_subjects"),
                      ("reserve", "reserve_subjects")):
        members = set(allocation[key])
        by_group[name] = {
            "n": len(members),
            "zarr_converted": sorted(members & converted),
            "conversion_errors": sorted(members & set(errors)),
            "missing_from_index": sorted(members - converted - set(errors)),
        }
    result = {
        "archive": "NEMAR nm000112 Zarr index, technical status only",
        "source_commit": index.get("source_commit"),
        "index_updated_utc": index.get("updated_utc"),
        "index_n_converted": len(converted),
        "index_n_errors": len(errors),
        "groups": by_group,
        "error_subjects": sorted(errors),
        "warning": "Zarr conversion failure is not proof a BDF reader cannot recover the raw file; verify on development samples before exclusion. No model outcome or trial labels were used."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, row in by_group.items():
        print(f"{name}: n={row['n']} converted={len(row['zarr_converted'])} "
              f"errors={len(row['conversion_errors'])} "
              f"IDs={row['conversion_errors']}")


if __name__ == "__main__":
    main()
