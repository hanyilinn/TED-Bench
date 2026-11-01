#!/usr/bin/env python3
"""Freeze a balanced four-GPU FACED 8/16-second development schedule."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


AMENDMENT = "emotion_faced_v1_corrected_window_length_development_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise RuntimeError("unexpected FACED development allocation")
    rng = random.Random(20260927)
    blocks = [(sid, family) for sid in subjects for family in FAMILIES]
    rng.shuffle(blocks)
    jobs = []
    for block_index, (sid, family) in enumerate(blocks):
        lengths = [8, 16]
        rng.shuffle(lengths)
        gpu_pair = (0, 1) if block_index % 2 == 0 else (2, 3)
        jobs.extend({"block": block_index, "subject": sid, "family": family,
                     "seconds": seconds, "gpu": gpu_pair[i]}
                    for i, seconds in enumerate(lengths))
    payload = {"amendment_id": AMENDMENT, "seed": 20260927,
               "development_subjects": subjects, "jobs": jobs}
    if args.output.exists():
        if json.loads(args.output.read_text(encoding="utf-8")) != payload:
            raise RuntimeError("saved window-length schedule mismatch")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.output)
    for job in jobs:
        print(f"{job['subject']} {job['family']} {job['seconds']} {job['gpu']}")


if __name__ == "__main__":
    main()
