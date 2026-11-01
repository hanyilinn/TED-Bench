#!/usr/bin/env python3
"""Independent local arithmetic/allocation audit of the FACED epoch screen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
MULTIPLIERS = ("1", "2", "4")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--factorial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding="utf-8"))
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    factorial = json.loads(args.factorial.read_text(encoding="utf-8"))
    subjects = schedule["development_subjects"]
    checks: dict[str, bool] = {}
    checks["allocation_20_unique"] = len(subjects) == len(set(subjects)) == 20
    checks["schedule_80_unique"] = len(schedule["jobs"]) == len({(j["subject"], j["family"]) for j in schedule["jobs"]}) == 80
    checks["no_confirmation_access"] = result["confirmation_access"] is False and schedule["confirmation_access"] is False
    rows = result["subjects"]
    checks["80_subject_family_rows"] = len(rows) == 80 and {(r["subject"], r["family"]) for r in rows} == {(s, f) for s in subjects for f in FAMILIES}
    checks["technical_parity_reported_pass"] = result["status"] == "valid" and not result["baseline_parity_failures"] and not result["fold_validation_failures"]
    checked_rows = 0
    checked_means = 0
    for family in FAMILIES:
        unit = [r for r in rows if r["family"] == family and r["status"] == "complete"]
        excluded = [r for r in rows if r["family"] == family and r["status"] == "ineligible"]
        control = factorial["families"][family]["cells"]["z_segment"]
        checks[f"{family}_eligibility"] = (
            len(unit) == (18 if family.startswith("V") else 16)
            and {r["subject"] for r in unit} == set(control["scores"])
            and {r["subject"] for r in excluded} == set(control["ineligible"])
        )
        for row in unit:
            old = control["scores"][row["subject"]]
            checks[f"{family}_{row['subject']}_baseline_score"] = (
                abs(row["macro_f1"]["1"] - old["macro_f1"]) <= 1e-10
                and row["class_counts"] == old["class_counts"]
            )
            checks[f"{family}_{row['subject']}_paired_arithmetic"] = (
                abs(row["delta_2_minus_1"] - (row["macro_f1"]["2"] - row["macro_f1"]["1"])) <= 1e-10
                and abs(row["delta_4_minus_1"] - (row["macro_f1"]["4"] - row["macro_f1"]["1"])) <= 1e-10
            )
            checked_rows += 1
        for m in MULTIPLIERS:
            observed = float(np.mean([r["macro_f1"][m] for r in unit]))
            checks[f"{family}_x{m}_mean"] = abs(observed - result["families"][family]["means"][m]) <= 1e-10
            checked_means += 1
    ranking = sorted(MULTIPLIERS, key=lambda m: (
        -sum(result["families"][f]["means"][m] >= 0.55 for f in FAMILIES),
        -np.mean([result["families"][f]["means"][m] for f in FAMILIES]), int(m)))
    chosen = ranking[0]
    passing = [f for f in FAMILIES if result["families"][f]["means"][chosen] >= 0.55]
    checks["selection_ranking"] = ranking == result["selection_ranking"]
    checks["selected_common_multiplier"] = chosen == result["selected_common_multiplier"]
    checks["passing_families"] = passing == result["selected_passing_families"]
    checks["progression_rule"] = result["advance_to_separately_frozen_denoiser_grid"] is (len(passing) >= 3)
    audit = {"status": "PASS" if all(checks.values()) else "FAIL",
             "checked_subject_scores": checked_rows, "checked_family_means": checked_means,
             "checks": checks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "checks": len(checks),
                      "failed": [key for key, value in checks.items() if not value]}, indent=2))
    if audit["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
