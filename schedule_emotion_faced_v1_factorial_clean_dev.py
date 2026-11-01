#!/usr/bin/env python3
"""Freeze a balanced seeded four-GPU schedule for the FACED 2x2 factorial."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


AMENDMENT = "emotion_faced_v1_corrected_clean_2x2_factorial_20260927"
CONFIGS = ("z_segment", "z_trial", "rms_segment", "rms_trial")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise RuntimeError("unexpected frozen development allocation")
    rng = random.Random(20260927)
    blocks = [(sid, family) for sid in subjects for family in FAMILIES]
    rng.shuffle(blocks)
    jobs = []
    for block_index, (sid, family) in enumerate(blocks):
        configs = list(CONFIGS)
        rng.shuffle(configs)
        jobs.extend({"block": block_index, "subject": sid, "family": family,
                     "config": config, "gpu": gpu}
                    for gpu, config in enumerate(configs))
    payload = {"amendment_id": AMENDMENT, "seed": 20260927,
               "development_subjects": subjects, "jobs": jobs}
    if args.output.exists():
        prior = json.loads(args.output.read_text(encoding="utf-8"))
        if prior != payload:
            raise RuntimeError("saved factorial schedule mismatch")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.output)
    for row in jobs:
        print(f"{row['subject']} {row['family']} {row['config']} {row['gpu']}")


if __name__ == "__main__":
    main()
