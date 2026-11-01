#!/usr/bin/env python3
"""Seeded four-GPU schedule for the fixed FACED joint V/A pilot."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = plan["pilot_subjects"]
    decoders = plan["decoders"]
    if (plan["plan_id"] != "emotion_faced_v1_joint_va_pilot_20260927"
            or plan["confirmation_access"] is not False
            or subjects != ["sub-000", "sub-001", "sub-041"]
            or decoders != ["TSception", "DeepConvNet"]
            or not set(subjects) <= set(allocation["development_subjects"])):
        raise RuntimeError("invalid pilot schedule inputs")
    jobs = [(sid, decoder, fold) for sid in subjects for decoder in decoders for fold in range(4)]
    seed = 20260927
    random.Random(seed).shuffle(jobs)
    rows = [{"subject": sid, "decoder": decoder, "fold": fold, "gpu": i % 4}
            for i, (sid, decoder, fold) in enumerate(jobs)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"plan_id": plan["plan_id"],
                                       "seed": seed, "jobs": rows}, indent=2) + "\n",
                           encoding="utf-8")
    for row in rows:
        print(f"{row['subject']} {row['decoder']} {row['fold']} {row['gpu']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
