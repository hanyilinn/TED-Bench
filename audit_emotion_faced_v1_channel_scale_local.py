#!/usr/bin/env python3
"""Recompute copied FACED channel-dispersion statistics without source EEG."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(args: argparse.Namespace) -> None:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    result = json.loads(args.result.read_text(encoding="utf-8"))
    checks = 0

    def require(ok: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not ok:
            raise RuntimeError(message)

    require(plan["plan_id"] == result["plan_id"], "plan identity mismatch")
    require(result["input_sha256"]["plan"] == digest(args.plan), "copied plan hash mismatch")
    require(result["n_subjects"] == len(result["rows"]) == 20, "subject count mismatch")
    require(len(result["channels"]) == 30 and len(set(result["channels"])) == 30,
            "channel list mismatch")
    require(result["label_access"] is False and result["confirmation_access"] is False
            and result["reserve_access"] is False and result["model_training"] is False,
            "declared boundary mismatch")
    require(len(set(row["subject"] for row in result["rows"])) == 20, "duplicate subject")
    max_channels = {}
    for key, vector_key in (("raw_uv", "raw_channel_rms_uv"),
                            ("global_segment_z", "global_segment_z_channel_rms")):
        max_channels[key] = Counter()
        for row in result["rows"]:
            values = row[vector_key]
            require(len(values) == 30 and all(math.isfinite(v) and v > 0 for v in values),
                    "invalid channel RMS vector")
            mean = statistics.mean(values)
            expected = {"min": min(values), "max": max(values),
                        "max_over_min": max(values) / min(values),
                        "cv": statistics.pstdev(values) / mean,
                        "median": statistics.median(values)}
            for metric, value in expected.items():
                require(abs(row[key][metric] - value) < 1e-10,
                        f"{row['subject']} {key} {metric} mismatch")
            max_channels[key][result["channels"][max(range(30), key=values.__getitem__)]] += 1
        for metric in ("max_over_min", "cv"):
            values = [row[key][metric] for row in result["rows"]]
            for aggregate, expected in (("median_subject", statistics.median(values)),
                                        ("min_subject", min(values)),
                                        ("max_subject", max(values))):
                require(abs(result["summary"][key][metric][aggregate] - expected) < 1e-10,
                        f"{key} {metric} {aggregate} mismatch")
    output = {"status": "PASS: copied channel-vector arithmetic and 20-subject scope",
              "checks": checks, "n_subjects": 20,
              "max_rms_channel_counts": {k: dict(v) for k, v in max_channels.items()},
              "input_sha256": {"plan": digest(args.plan), "result": digest(args.result)},
              "scope_limit": "Does not independently reread the 20 source EEG caches."}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, default=Path("emotion_faced_v1_channel_scale_diagnostic_plan_20260927.json"))
    p.add_argument("--result", type=Path, default=Path("paper_outputs/emotion_faced_v1_development_diagnosis_20260926/channel_scale_20260927/summary.json"))
    p.add_argument("--output", type=Path, default=Path("paper_outputs/emotion_faced_v1_development_diagnosis_20260926/channel_scale_20260927/LOCAL_AUDIT.json"))
    run(p.parse_args())
