#!/usr/bin/env python3
"""Subject-level clean-signal comparison for two FACED development arms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ARMS = ("clean", "augmented")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def ci95(values, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(20000, len(values)), replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(draws, [0.025, 0.975])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cross-root", type=Path, required=True)
    p.add_argument("--within-summary", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    within = json.loads(args.within_summary.read_text(encoding="utf-8"))
    summary = {"stage": "FACED development-only cross-subject clean screen",
               "comparison": "subject-disjoint GroupKFold versus within-subject four-fold",
               "confirmation_access": False, "arms": {}}
    for arm in ARMS:
        families = {}
        for family in FAMILIES:
            subject_rows = {}
            declared_eligible = None
            for fold in range(4):
                path = args.cross_root / arm / family / f"fold{fold}.json"
                manifest = json.loads(path.read_text(encoding="utf-8"))
                if manifest.get("status") != "complete":
                    raise RuntimeError(f"incomplete cross-subject model {path}")
                eligible = set(manifest["all_eligible_subjects"])
                if declared_eligible is None:
                    declared_eligible = eligible
                elif eligible != declared_eligible:
                    raise RuntimeError(f"eligible set changed across folds: {family}")
                for sid, row in manifest["test_rows"].items():
                    if sid in subject_rows or sid not in eligible:
                        raise RuntimeError(f"duplicate or ineligible outer-test subject: {sid}")
                    subject_rows[sid] = row
            within_rows = within["families"][family]["subject_rows"]
            if set(subject_rows) != declared_eligible or set(subject_rows) != set(within_rows):
                raise RuntimeError(f"incomplete or mismatched outer-test subjects: {arm}/{family}")
            scores = [subject_rows[s]["macro_f1"] for s in sorted(subject_rows)]
            delta = [subject_rows[s]["macro_f1"] - within_rows[s]["macro_f1"]
                     for s in sorted(subject_rows)]
            families[family] = {
                "n_eligible_subjects": len(subject_rows),
                "mean_clean_macro_f1": float(np.mean(scores)),
                "clean_ci95_descriptive": ci95(scores, 20260926 + len(arm) + len(family)),
                "mean_within_subject_macro_f1": within["families"][family]["mean_clean_macro_f1"],
                "mean_cross_minus_within": float(np.mean(delta)),
                "paired_delta_ci95_descriptive": ci95(delta, 20260927 + len(arm) + len(family)),
                "positive_delta_subjects": sum(d > 0 for d in delta),
                "clean_threshold_0_55_met_descriptive": float(np.mean(scores)) >= 0.55,
                "subject_rows": subject_rows,
            }
        summary["arms"][arm] = {"families": families}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# FACED subject-disjoint decoder development comparison", "",
             "All results are on preallocated development subjects. The independent confirmation set remains unopened.", "",
             "| Arm | Family | Eligible | Clean macro-F1 | Versus within-subject | Clean ≥0.55? |",
             "|---|---|---:|---:|---:|:---:|"]
    for arm in ARMS:
        for family in FAMILIES:
            row = summary["arms"][arm]["families"][family]
            lines.append(f"| {arm} | {family} | {row['n_eligible_subjects']}/20 | "
                         f"{row['mean_clean_macro_f1']:.4f} | "
                         f"{row['mean_cross_minus_within']:+.4f} | "
                         f"{'yes' if row['clean_threshold_0_55_met_descriptive'] else 'no'} |")
    lines.append("")
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
