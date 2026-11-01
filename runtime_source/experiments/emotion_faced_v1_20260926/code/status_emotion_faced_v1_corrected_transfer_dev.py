#!/usr/bin/env python3
"""Read-only status snapshot for the 80-job FACED corrected-transfer schedule."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--schedule", type=Path, required=True)
    p.add_argument("--analysis-root", type=Path, required=True)
    p.add_argument("--launcher-pid", type=int, required=True)
    args = p.parse_args()
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    jobs = schedule["jobs"]
    if len(jobs) != 80:
        raise RuntimeError("expected 80 scheduled jobs")
    counts = {"complete": 0, "ineligible": 0, "pending": 0, "other": 0}
    partial = []
    for job in jobs:
        directory = args.model_root / job["family"] / job["subject"]
        path = directory / "summary.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if (row.get("family") != job["family"]
                    or row.get("subject") != job["subject"]):
                raise RuntimeError(f"summary identity mismatch: {path}")
            counts[row["status"] if row["status"] in counts else "other"] += 1
        else:
            counts["pending"] += 1
            folds = sorted(path.name for path in directory.glob("fold*.pt"))
            if folds:
                partial.append({"family": job["family"], "subject": job["subject"],
                                "fold_checkpoints": folds})
    try:
        os.kill(args.launcher_pid, 0)
        launcher_alive = True
    except ProcessLookupError:
        launcher_alive = False
    result = {"amendment_id": schedule["amendment_id"],
              "scheduled": len(jobs), "status_counts": counts,
              "partial_jobs": partial[:8], "partial_jobs_total": len(partial),
              "launcher_pid": args.launcher_pid, "launcher_alive": launcher_alive,
              "completion_marker": (args.analysis_root.parent / "CORRECTED_TRANSFER_DEV_COMPLETE").exists(),
              "final_summary_exists": (args.analysis_root / "final" / "summary.json").exists()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
