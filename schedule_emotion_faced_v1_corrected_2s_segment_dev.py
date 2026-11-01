#!/usr/bin/env python3
"""Freeze the four-GPU schedule for the FACED corrected 2-s development arm."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


AMENDMENT = "emotion_faced_v1_corrected_2s_segment_dev_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--amendment", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    plan = json.loads(args.amendment.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if (plan.get("amendment_id") != AMENDMENT
            or plan.get("confirmation_access") is not False
            or len(subjects) != 20 or len(set(subjects)) != 20):
        raise RuntimeError("frozen plan/allocation mismatch")
    blocks = [(sid, family) for sid in subjects for family in FAMILIES]
    random.Random(20260927).shuffle(blocks)
    jobs = [{"subject": sid, "family": family, "gpu": i % 4}
            for i, (sid, family) in enumerate(blocks)]
    payload = {"amendment_id": AMENDMENT, "seed": 20260927,
               "development_subjects": subjects, "jobs": jobs,
               "confirmation_access": False}
    if args.output.exists():
        if json.loads(args.output.read_text(encoding="utf-8")) != payload:
            raise RuntimeError("existing 2-s schedule mismatch")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.output)
    for row in jobs:
        print(f"{row['subject']} {row['family']} {row['gpu']}")


if __name__ == "__main__":
    main()
