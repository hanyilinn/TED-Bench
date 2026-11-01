#!/usr/bin/env python3
"""Check copied FACED development join summary against frozen allocation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    args = parser.parse_args()
    content = args.summary.read_bytes()
    summary = json.loads(content)
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    rows = summary["rows"]
    checks = {
        "subject_set": len(rows) == 20 and {row["subject"] for row in rows}
        == set(allocation["development_subjects"]),
        "no_confirm_or_reserve": not ({row["subject"] for row in rows}
        & (set(allocation["confirmation_subjects"]) | set(allocation["reserve_subjects"])))
        and summary["confirmation_or_reserve_files_read"] is False,
        "trial_accounting": all(row["video_trials_checked"] == 28 for row in rows)
        and sum(row["video_trials_checked"] for row in rows)
        == summary["video_trials_checked"] == 560,
        "rating_accounting": all(row["endpoint_trial_ratings_checked"] == 56 for row in rows)
        and sum(row["endpoint_trial_ratings_checked"] for row in rows)
        == summary["endpoint_trial_ratings_checked"] == 1120,
        "no_reported_failure": summary["all_pass"] is True and not summary["failures"]
        and all(row["all_checks_pass"] is True for row in rows),
    }
    print(json.dumps({
        "summary_sha256": hashlib.sha256(content).hexdigest(),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
