#!/usr/bin/env python3
"""Independent local arithmetic/allocation audit of the joint V/A pilot summary."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def macro_f1(truth: list[int], predicted: list[int]) -> float:
    values = []
    for cls in (0, 1):
        tp = sum(a == cls and b == cls for a, b in zip(truth, predicted))
        fp = sum(a != cls and b == cls for a, b in zip(truth, predicted))
        fn = sum(a == cls and b != cls for a, b in zip(truth, predicted))
        values.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return sum(values) / 2


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.summary.read_text(encoding="utf-8"))
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    subjects = plan["pilot_subjects"]
    gate = plan["pilot_gate"]
    expected_jobs = {(sid, decoder, fold) for sid in subjects
                     for decoder in plan["decoders"] for fold in range(4)}
    actual_jobs = {(job["subject"], job["decoder"], job["fold"])
                   for job in schedule["jobs"]}
    checks = {
        "schedule_24_unique_jobs": len(schedule["jobs"]) == 24
        and actual_jobs == expected_jobs,
        "subject_family_coverage": len(result["subject_rows"]) == 12
        and {(row["family"], row["subject"]) for row in result["subject_rows"]}
        == {(family, sid) for family in ("V_TS", "A_TS", "V_DC", "A_DC")
            for sid in subjects},
        "all_fold_jobs_complete": result["all_24_fold_jobs_complete"] is True,
        "confirmation_closed": result["confirmation_access"] is False,
        "each_subject_metric": True,
        "family_arithmetic_and_gate": True,
        "overall_gate": True,
    }
    for row in result["subject_rows"]:
        if (len(row["labels"]) != 28 or len(row["joint_predictions"]) != 28
                or len(row["single_sham_predictions"]) != 28
                or row["n_video_trials"] != 28
                or not close(macro_f1(row["labels"], row["joint_predictions"]),
                             row["joint_macro_f1"])
                or not close(macro_f1(row["labels"], row["single_sham_predictions"]),
                             row["single_sham_macro_f1"])
                or not close(row["joint_macro_f1"] - row["single_sham_macro_f1"],
                             row["paired_gain"])):
            checks["each_subject_metric"] = False
    for family in ("V_TS", "A_TS", "V_DC", "A_DC"):
        rows = [row for row in result["subject_rows"] if row["family"] == family]
        summaries = [row for row in result["family_rows"] if row["family"] == family]
        if len(rows) != 3 or len(summaries) != 1:
            checks["family_arithmetic_and_gate"] = False
            continue
        summary = summaries[0]
        joint = sum(row["joint_macro_f1"] for row in rows) / 3
        control = sum(row["single_sham_macro_f1"] for row in rows) / 3
        gain = sum(row["paired_gain"] for row in rows) / 3
        positive = sum(row["paired_gain"] > 0 for row in rows)
        passes = (joint >= gate["minimum_joint_clean_macro_f1"]
                  and gain >= gate["minimum_paired_gain"]
                  and positive >= gate["minimum_positive_subjects_of_three"])
        if not (close(joint, summary["joint_clean_macro_f1_mean"])
                and close(control, summary["single_sham_clean_macro_f1_mean"])
                and close(gain, summary["paired_gain_mean"])
                and positive == summary["positive_subjects"]
                and passes is summary["pilot_family_pass"]):
            checks["family_arithmetic_and_gate"] = False
    passes = sum(row["pilot_family_pass"] for row in result["family_rows"])
    checks["overall_gate"] = (
        len(result["family_rows"]) == 4
        and passes == result["passing_families"]
        and (passes >= gate["minimum_passing_families"])
        is result["advance_to_full_development"]
    )
    print(json.dumps({"checks": checks, "all_checks_pass": all(checks.values())}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
