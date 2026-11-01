#!/usr/bin/env python3
"""Freeze a reproducible four-GPU FACED corrected-transfer development schedule."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


AMENDMENT = "emotion_faced_v1_corrected_transfer_full_dev_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if (amendment.get("amendment_id") != AMENDMENT
            or amendment.get("confirmation_access") is not False
            or len(subjects) != 20 or len(set(subjects)) != 20):
        raise RuntimeError("amendment/allocation mismatch")
    pairs = [(sid, family) for sid in subjects for family in FAMILIES]
    random.Random(20260927).shuffle(pairs)
    jobs = [{"index": i, "subject": sid, "family": family, "gpu": i % 4}
            for i, (sid, family) in enumerate(pairs)]
    if len(jobs) != 80 or len({(j["subject"], j["family"]) for j in jobs}) != 80:
        raise RuntimeError("invalid schedule coverage")
    payload = {"amendment_id": AMENDMENT, "seed": 20260927,
               "development_subjects": subjects, "jobs": jobs}
    if args.output.exists():
        if json.loads(args.output.read_text(encoding="utf-8")) != payload:
            raise RuntimeError("saved transfer schedule mismatch")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for job in jobs:
        print(f"{job['subject']} {job['family']} {job['gpu']}")


if __name__ == "__main__":
    main()
