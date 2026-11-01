#!/usr/bin/env python3
"""Audit corrected-cache TSception trial-loss development against corrected controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PILOT = {"sub-000", "sub-001", "sub-041"}
FAMILIES = ("V_TS", "A_TS")
AMENDMENT = "emotion_faced_v1_corrected_ts_trial_loss_development_20260926"


def summarize(rows: dict, baseline: dict, seed: int) -> dict:
    subjects = sorted(rows)
    score = np.asarray([rows[s]["macro_f1"] for s in subjects], dtype=float)
    control = np.asarray([baseline[s]["corrected_macro_f1"] for s in subjects], dtype=float)
    delta = score - control
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(subjects), size=(20000, len(subjects)))
    return {
        "subjects": subjects,
        "n_subjects": len(subjects),
        "mean_trial_loss_macro_f1": float(score.mean()),
        "mean_matched_corrected_fixed_epoch_macro_f1": float(control.mean()),
        "mean_paired_difference": float(delta.mean()),
        "positive_subjects": int((delta > 0).sum()),
        "trial_loss_mean_ci95_descriptive": np.quantile(score[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        "paired_mean_ci95_descriptive": np.quantile(delta[idx].mean(axis=1), [0.025, 0.975]).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--corrected-screen", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20 or not PILOT <= set(subjects):
        raise RuntimeError("unexpected development allocation")
    screen = json.loads(args.corrected_screen.read_text(encoding="utf-8"))
    if screen.get("confirmation_access") is not False:
        raise RuntimeError("unexpected corrected-screen provenance")
    families = {}
    for family in FAMILIES:
        control = {
            row["subject"]: row
            for row in screen["families"][family]["completed_subjects"]
        }
        rows, excluded = {}, {}
        for sid in subjects:
            path = args.model_root / family / sid / "summary.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("subject") != sid or row.get("family") != family or row.get("amendment_id") != AMENDMENT:
                raise RuntimeError(f"identity or amendment mismatch: {path}")
            if row["status"] == "ineligible":
                excluded[sid] = row["class_counts"]
            elif row["status"] == "complete":
                if sid not in control or row["class_counts"] != control[sid]["class_counts"] or len(row["predictions"]) != 28:
                    raise RuntimeError(f"class-count or prediction mismatch: {path}")
                rows[sid] = row
            else:
                raise RuntimeError(f"incomplete result: {path}")
        if set(rows) != set(control):
            raise RuntimeError(f"eligible-subject mismatch: {family}")
        overall = summarize(rows, control, 20260926 + len(family))
        pilot = summarize({s: r for s, r in rows.items() if s in PILOT}, control, 20260927 + len(family))
        nonpilot = summarize({s: r for s, r in rows.items() if s not in PILOT}, control, 20260928 + len(family))
        families[family] = {
            "overall": overall,
            "previously_probed_three": pilot,
            "remaining_development": nonpilot,
            "clean_prerequisite_pass": overall["mean_trial_loss_macro_f1"] >= 0.55,
            "excluded_class_counts": excluded,
            "subject_rows": {
                s: {"macro_f1": r["macro_f1"], "accuracy": r["accuracy"], "class_counts": r["class_counts"], "predictions": r["predictions"]}
                for s, r in rows.items()
            },
        }
    payload = {
        "amendment_id": AMENDMENT,
        "stage": "FACED corrected-cache TSception trial-loss development",
        "subjects": subjects,
        "confirmation_access": False,
        "families": families,
        "two_TS_families_clean_pass": all(r["clean_prerequisite_pass"] for r in families.values()),
        "four_family_task_gate": "not passed: DeepConvNet and denoising effects not tested here",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# FACED corrected-cache TSception trial-loss development",
        "",
        "All results are development-only; subject is the independent unit. The original four-family clean gate and denoising gate are unchanged.",
        "",
        "| Family | Group | N | Trial-loss macro-F1 | Corrected fixed-epoch | Paired difference |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for family, family_row in families.items():
        for key, label in (("previously_probed_three", "previously probed"), ("remaining_development", "remaining development"), ("overall", "all development")):
            item = family_row[key]
            lines.append(
                f"| {family} | {label} | {item['n_subjects']} | {item['mean_trial_loss_macro_f1']:.4f} | "
                f"{item['mean_matched_corrected_fixed_epoch_macro_f1']:.4f} | {item['mean_paired_difference']:+.4f} |"
            )
    lines.extend(["", "This TS-only diagnostic cannot establish the four-family clean prerequisite or denoising recovery.", ""])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
