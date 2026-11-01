#!/usr/bin/env python3
"""Freeze one seeded four-GPU schedule for the FACED epoch-curve screen."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


AMENDMENT = "emotion_faced_v1_corrected_epoch_curve_dev_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    plan = json.loads(args.amendment.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if (len(subjects) != 20 or len(set(subjects)) != 20
            or plan.get("amendment_id") != AMENDMENT
            or plan.get("confirmation_access") is not False):
        raise RuntimeError("frozen plan/allocation mismatch")
    blocks = [(sid, family) for sid in subjects for family in FAMILIES]
    random.Random(20260927).shuffle(blocks)
    jobs = [{"subject": sid, "family": family, "gpu": index % 4}
            for index, (sid, family) in enumerate(blocks)]
    payload = {"amendment_id": AMENDMENT, "seed": 20260927,
               "development_subjects": subjects, "jobs": jobs,
               "confirmation_access": False}
    if args.output.exists():
        if json.loads(args.output.read_text(encoding="utf-8")) != payload:
            raise RuntimeError("existing schedule differs")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.output)
    for job in jobs:
        print(f"{job['subject']} {job['family']} {job['gpu']}")


if __name__ == "__main__":
    main()
