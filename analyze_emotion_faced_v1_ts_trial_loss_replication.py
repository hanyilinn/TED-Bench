#!/usr/bin/env python3
"""Full FACED development replication of pilot TSception trial-loss gain."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PILOT = {"sub-000", "sub-001", "sub-041"}
FAMILIES = ("V_TS", "A_TS")


def bootstrap_ci(values: list[float], seed: int) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(arr, size=(20000, len(arr)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def score_set(rows: dict, baseline_rows: dict, seed: int) -> dict:
    subjects = sorted(rows)
    scores = [rows[s]["macro_f1"] for s in subjects]
    reference = [baseline_rows[s]["macro_f1"] for s in subjects]
    delta = [a - b for a, b in zip(scores, reference)]
    return {
        "n_subjects": len(subjects), "subjects": subjects,
        "mean_trial_loss_macro_f1": float(np.mean(scores)),
        "clean_ci95_descriptive": bootstrap_ci(scores, seed),
        "mean_matched_fixed_epoch_macro_f1": float(np.mean(reference)),
        "mean_paired_delta": float(np.mean(delta)),
        "paired_delta_ci95_descriptive": bootstrap_ci(delta, seed + 1),
        "positive_subjects": sum(x > 0 for x in delta),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--fixed-summary", type=Path, required=True)
    p.add_argument("--development-allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
    development = allocation["development_subjects"]
    if len(development) != 20 or len(set(development)) != 20 or not PILOT <= set(development):
        raise RuntimeError("unexpected FACED development allocation")
    fixed = json.loads(args.fixed_summary.read_text(encoding="utf-8"))
    families = {}
    for family in FAMILIES:
        rows, excluded = {}, {}
        baseline_rows = fixed["arms"]["clean"]["families"][family]["subject_rows"]
        for sid in development:
            path = args.model_root / family / sid / "summary.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["subject"] != sid or row["family"] != family:
                raise RuntimeError(f"result identity mismatch: {path}")
            if row["status"] == "ineligible":
                excluded[sid] = row["class_counts"]
            elif row["status"] == "complete":
                if row["class_counts"] != baseline_rows[sid]["class_counts"] or len(row["predictions"]) != 28:
                    raise RuntimeError(f"label/prediction mismatch: {path}")
                rows[sid] = row
            else:
                raise RuntimeError(f"incomplete result: {path}")
        if set(rows) != set(baseline_rows):
            raise RuntimeError(f"eligible subject mismatch for {family}")
        pilot_rows = {sid: row for sid, row in rows.items() if sid in PILOT}
        nonpilot_rows = {sid: row for sid, row in rows.items() if sid not in PILOT}
        if len(pilot_rows) != 3:
            raise RuntimeError("original pilot subjects missing")
        overall = score_set(rows, baseline_rows, 20260926 + len(family))
        pilot = score_set(pilot_rows, baseline_rows, 20260927 + len(family))
        nonpilot = score_set(nonpilot_rows, baseline_rows, 20260928 + len(family))
        replicate = (nonpilot["mean_trial_loss_macro_f1"] >= 0.55 and
                     nonpilot["mean_paired_delta"] >= 0.03)
        families[family] = {
            "overall": overall, "original_pilot": pilot,
            "nonpilot_development_replication": nonpilot,
            "replication_screen_pass": replicate,
            "excluded_class_counts": excluded,
            "subject_rows": {sid: {"macro_f1": row["macro_f1"],
                                   "accuracy": row["accuracy"],
                                   "class_counts": row["class_counts"],
                                   "predictions": row["predictions"]}
                             for sid, row in rows.items()},
        }
    payload = {
        "amendment_id": "emotion_faced_v1_ts_trial_loss_full_dev_replication_20260926",
        "stage": "FACED exploratory full development; confirmation unopened",
        "confirmation_access": False,
        "families": families,
        "both_TS_families_replicate": all(x["replication_screen_pass"] for x in families.values()),
        "original_four_family_task_gate": "not tested or passed: DeepConvNet and denoising effects unresolved",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED TSception trial-loss full-development replication", "",
             "This TS-only extension followed a failed four-family pilot and is exploratory. "
             "The original three pilot participants are shown separately from the remaining development participants. "
             "No FACED confirmation data were opened.", "",
             "| Family | Group | N | Trial-loss macro-F1 | Matched fixed-epoch | Paired delta | >=0.55 and >=+0.03? |",
             "|---|---|---:|---:|---:|---:|:---:|"]
    for family, row in families.items():
        for key, label in (("original_pilot", "pilot"),
                           ("nonpilot_development_replication", "nonpilot development"),
                           ("overall", "all development")):
            x = row[key]
            passes = (x["mean_trial_loss_macro_f1"] >= 0.55 and x["mean_paired_delta"] >= 0.03)
            lines.append(f"| {family} | {label} | {x['n_subjects']} | "
                         f"{x['mean_trial_loss_macro_f1']:.4f} | "
                         f"{x['mean_matched_fixed_epoch_macro_f1']:.4f} | "
                         f"{x['mean_paired_delta']:+.4f} | {'yes' if passes else 'no'} |")
    lines.extend(["", f"Both TSception families replicate on nonpilot development subjects: "
                  f"{'YES' if payload['both_TS_families_replicate'] else 'NO'}.",
                  "DeepConvNet and denoising recovery remain unresolved; this is not the original task-gate pass.", ""])
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
