#!/usr/bin/env python3
"""Paired subject-level comparison of early32 and late32 FACED development arms."""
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
    return [float(v) for v in np.quantile(draws, [0.025, 0.975])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--late-model-root", type=Path, required=True)
    p.add_argument("--early-fixed-summary", type=Path, required=True)
    p.add_argument("--development-allocation", type=Path, required=True)
    p.add_argument("--late-cache-root", type=Path, required=True)
    p.add_argument("--alignment-audit", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    audit = json.loads(args.alignment_audit.read_text(encoding="utf-8"))
    if len(subjects) != 20 or set(audit["subjects"]) != set(subjects) or \
            not audit["all_label_and_montage_hashes_identical"]:
        raise RuntimeError("late32 development alignment audit is incomplete")
    early = json.loads(args.early_fixed_summary.read_text(encoding="utf-8"))
    output = {"amendment_id": "emotion_faced_v1_late32_development_20260926",
              "stage": "development timing comparison only",
              "confirmation_access": False, "subjects": subjects, "arms": {}}
    for arm in ARMS:
        families = {}
        for family in FAMILIES:
            late_rows, excluded = {}, {}
            for sid in subjects:
                metadata = json.loads((args.late_cache_root / f"{sid}.json").read_text(encoding="utf-8"))
                if metadata["window_mode"] != "late32":
                    raise RuntimeError(f"wrong late32 cache: {sid}")
                path = args.late_model_root / arm / family / sid / "summary.json"
                row = json.loads(path.read_text(encoding="utf-8"))
                if row["subject"] != sid or row["family"] != family or row["arm"] != arm:
                    raise RuntimeError(f"model summary identity mismatch: {path}")
                if row["status"] == "ineligible":
                    excluded[sid] = row["class_counts"]
                elif row["status"] == "complete":
                    late_rows[sid] = row
                else:
                    raise RuntimeError(f"incomplete late32 model: {path}")
            early_family = early["arms"][arm]["families"][family]
            early_rows = early_family["subject_rows"]
            if set(late_rows) != set(early_rows):
                raise RuntimeError(f"early/late subject eligibility differs: {arm}/{family}")
            scores = [late_rows[s]["macro_f1"] for s in sorted(late_rows)]
            paired = [late_rows[s]["macro_f1"] - early_rows[s]["macro_f1"]
                      for s in sorted(late_rows)]
            families[family] = {
                "n_eligible_subjects": len(late_rows), "excluded_class_counts": excluded,
                "mean_early32_macro_f1": early_family["mean_clean_macro_f1"],
                "mean_late32_macro_f1": float(np.mean(scores)),
                "late32_clean_ci95_descriptive": ci95(scores, 20260926 + len(arm) + len(family)),
                "mean_late_minus_early": float(np.mean(paired)),
                "paired_delta_ci95_descriptive": ci95(paired, 20260927 + len(arm) + len(family)),
                "positive_delta_subjects": sum(x > 0 for x in paired),
                "clean_requirement_0_55_met": float(np.mean(scores)) >= 0.55,
                "subject_rows": {sid: {"macro_f1": row["macro_f1"],
                                       "class_counts": row["class_counts"],
                                       "predictions": row["predictions"]}
                                 for sid, row in late_rows.items()}}
        passed = [fam for fam, row in families.items() if row["clean_requirement_0_55_met"]]
        output["arms"][arm] = {
            "families": families, "clean_passed_families": passed,
            "clean_task_advance_screen": (len(passed) >= 3 and
                                          {fam[0] for fam in passed} == {"V", "A"} and
                                          {fam.split("_")[1] for fam in passed} == {"TS", "DC"})}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    lines = ["# FACED late32 versus early32 development timing comparison", "",
             "Identical subjects, self-report labels, montage, 32-second duration, trial folds, "
             "and fixed-epoch training settings. Confirmation data remain unopened.", "",
             "| Arm | Family | Eligible | Early32 clean | Late32 clean | Paired change | Positive subjects | ≥0.55? |",
             "|---|---|---:|---:|---:|---:|---:|:---:|"]
    for arm in ARMS:
        for family in FAMILIES:
            row = output["arms"][arm]["families"][family]
            lines.append(f"| {arm} | {family} | {row['n_eligible_subjects']}/20 | "
                         f"{row['mean_early32_macro_f1']:.4f} | "
                         f"{row['mean_late32_macro_f1']:.4f} | "
                         f"{row['mean_late_minus_early']:+.4f} | "
                         f"{row['positive_delta_subjects']}/{row['n_eligible_subjects']} | "
                         f"{'yes' if row['clean_requirement_0_55_met'] else 'no'} |")
    for arm in ARMS:
        lines.append(f"\n{arm} clean-task advance screen: "
                     f"{'PASS' if output['arms'][arm]['clean_task_advance_screen'] else 'FAIL'}")
    lines.append("")
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
