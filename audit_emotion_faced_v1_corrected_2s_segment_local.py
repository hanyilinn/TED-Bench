#!/usr/bin/env python3
"""Independent arithmetic/allocation audit of the FACED 2-s aggregate."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
AMENDMENT = "emotion_faced_v1_corrected_2s_segment_dev_20260927"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--schedule", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--factorial", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    control = json.loads(args.factorial.read_text(encoding="utf-8"))
    report = args.report.read_text(encoding="utf-8")
    require(summary["amendment_id"] == schedule["amendment_id"] == AMENDMENT,
            "amendment mismatch")
    require(summary["confirmation_access"] is False
            and schedule["confirmation_access"] is False, "confirmation access mismatch")
    subjects = summary["subjects"]
    require(len(subjects) == 20 and len(set(subjects)) == 20
            and schedule["development_subjects"] == subjects, "allocation mismatch")
    jobs = schedule["jobs"]
    expected = {(s, f) for s in subjects for f in FAMILIES}
    require(len(jobs) == 80
            and {(j["subject"], j["family"]) for j in jobs} == expected,
            "schedule coverage mismatch")
    require(schedule["seed"] == 20260927
            and [sum(j["gpu"] == g for j in jobs) for g in range(4)] == [20] * 4,
            "GPU schedule imbalance")
    means = {}
    for family in FAMILIES:
        row = summary["families"][family]
        scores = row["scores"]
        old_scores = row["matched_4s_z_segment_scores"]
        excluded = row["ineligible_subjects"]
        expected_n = 18 if family.startswith("V") else 16
        require(len(scores) == expected_n and len(excluded) == 20 - expected_n
                and set(scores) | set(excluded) == set(subjects)
                and not (set(scores) & set(excluded)),
                f"eligibility mismatch: {family}")
        require(set(scores) == set(old_scores), f"paired score mismatch: {family}")
        control_cell = control["families"][family]["cells"]["z_segment"]
        require(set(control_cell["scores"]) == set(scores),
                f"local factorial control subject set mismatch: {family}")
        values = [scores[s]["macro_f1"] for s in sorted(scores)]
        old = [old_scores[s] for s in sorted(scores)]
        deltas = [v - o for v, o in zip(values, old)]
        for sid in scores:
            require(abs(old_scores[sid] - control_cell["scores"][sid]["macro_f1"]) < 1e-12
                    and scores[sid]["cache_sha256"]
                    == control_cell["scores"][sid]["cache_sha256"],
                    f"independent control mismatch: {family}/{sid}")
        mean = statistics.mean(values)
        require(abs(mean - row["macro_f1_2s"]["mean"]) < 1e-12
                and abs(mean - summary["family_means"][family]) < 1e-12
                and abs(statistics.mean(old) - row["macro_f1_4s"]["mean"]) < 1e-12
                and abs(statistics.mean(deltas) - row["paired_2s_minus_4s"]["mean"]) < 1e-12,
                f"arithmetic mismatch: {family}")
        require(f"| {family} | {expected_n} | {statistics.mean(old):.4f} | "
                f"{mean:.4f} | {statistics.mean(deltas):+.4f} |" in report,
                f"report row mismatch: {family}")
        means[family] = mean
    passing = [family for family in FAMILIES if means[family] >= 0.55]
    require(passing == summary["passing_families"]
            and len(passing) == summary["n_passing_families"]
            and summary["advance_to_separately_frozen_denoising_grid"] == (len(passing) >= 3),
            "fixed progression gate mismatch")
    result = {"status": "PASS", "amendment_id": AMENDMENT,
              "scope": "aggregate arithmetic, local matched 4-s scores, schedule and copied-file hashes; does not reread source EEG or 2-s checkpoints",
              "n_jobs": len(jobs), "n_eligible": sum(len(summary["families"][f]["scores"]) for f in FAMILIES),
              "n_ineligible": sum(len(summary["families"][f]["ineligible_subjects"]) for f in FAMILIES),
              "family_means": means, "n_passing_families": len(passing),
              "advance": len(passing) >= 3,
              "sha256": {"summary": sha256(args.summary), "schedule": sha256(args.schedule),
                         "report": sha256(args.report), "local_factorial": sha256(args.factorial)}}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
