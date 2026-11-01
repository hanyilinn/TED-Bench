#!/usr/bin/env python3
"""Subject-level FACED fixed-epoch development screen against the first baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ARMS = ("clean", "augmented")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def ci95(values, seed):
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(arr, size=(20000, len(arr)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--within-summary", type=Path, required=True)
    p.add_argument("--development-allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise RuntimeError("unexpected development allocation")
    within = json.loads(args.within_summary.read_text(encoding="utf-8"))
    payload = {"amendment_id": "emotion_faced_v1_full_outer_train_fixed_epoch_dev_20260926",
               "stage": "development only", "confirmation_access": False,
               "subjects": subjects, "arms": {}}
    for arm in ARMS:
        families = {}
        for family in FAMILIES:
            rows, excluded = {}, {}
            for sid in subjects:
                path = args.model_root / arm / family / sid / "summary.json"
                row = json.loads(path.read_text(encoding="utf-8"))
                if row["subject"] != sid or row["family"] != family or row["arm"] != arm:
                    raise RuntimeError(f"summary identity mismatch: {path}")
                if row["status"] == "ineligible":
                    excluded[sid] = row["class_counts"]
                elif row["status"] == "complete":
                    rows[sid] = row
                else:
                    raise RuntimeError(f"incomplete subject: {path}")
            within_rows = within["families"][family]["subject_rows"]
            if set(rows) != set(within_rows):
                raise RuntimeError(f"eligible subject mismatch: {family} {arm}")
            scores = [rows[s]["macro_f1"] for s in sorted(rows)]
            delta = [rows[s]["macro_f1"] - within_rows[s]["macro_f1"] for s in sorted(rows)]
            families[family] = {
                "n_eligible_subjects": len(rows), "n_excluded_subjects": len(excluded),
                "excluded_class_counts": excluded,
                "mean_clean_macro_f1": float(np.mean(scores)),
                "clean_ci95_descriptive": ci95(scores, 20260926 + len(arm) + len(family)),
                "mean_fixed_minus_original": float(np.mean(delta)),
                "paired_delta_ci95_descriptive": ci95(delta, 20260927 + len(arm) + len(family)),
                "positive_delta_subjects": sum(d > 0 for d in delta),
                "clean_requirement_0_55_met": float(np.mean(scores)) >= 0.55,
                "subject_rows": {sid: {"macro_f1": row["macro_f1"],
                                       "accuracy": row["accuracy"],
                                       "class_counts": row["class_counts"],
                                       "predictions": row["predictions"]}
                                 for sid, row in rows.items()},
            }
        passed = [family for family, row in families.items() if row["clean_requirement_0_55_met"]]
        payload["arms"][arm] = {
            "families": families, "clean_passed_families": passed,
            "clean_task_advance_screen": (len(passed) >= 3 and
                                          {f[0] for f in passed} == {"V", "A"} and
                                          {f.split("_")[1] for f in passed} == {"TS", "DC"})
        }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = ["# FACED full-outer-train fixed-epoch development screen", "",
             "All comparisons use paired eligible subjects and the original trial-level outer folds. "
             "This is not independent confirmation.", "",
             "| Arm | Family | Eligible | Clean macro-F1 | Change vs original | Positive subjects | ≥0.55? |",
             "|---|---|---:|---:|---:|---:|:---:|"]
    for arm in ARMS:
        for family in FAMILIES:
            row = payload["arms"][arm]["families"][family]
            lines.append(f"| {arm} | {family} | {row['n_eligible_subjects']}/20 | "
                         f"{row['mean_clean_macro_f1']:.4f} | "
                         f"{row['mean_fixed_minus_original']:+.4f} | "
                         f"{row['positive_delta_subjects']}/{row['n_eligible_subjects']} | "
                         f"{'yes' if row['clean_requirement_0_55_met'] else 'no'} |")
    for arm in ARMS:
        lines.append(f"\n{arm} clean-task advance screen: "
                     f"{'PASS' if payload['arms'][arm]['clean_task_advance_screen'] else 'FAIL'}")
    lines.append("")
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
