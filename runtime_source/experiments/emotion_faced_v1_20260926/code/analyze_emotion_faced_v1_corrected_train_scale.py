#!/usr/bin/env python3
"""Audit full corrected FACED fold-RMS clean screen against matched controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


AMENDMENT = "emotion_faced_v1_corrected_train_scale_development_20260926"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
PILOT = {"sub-000", "sub-001", "sub-041"}


def describe(rows: dict, control: dict, seed: int) -> dict:
    subjects = sorted(rows)
    scores = np.asarray([rows[s]["macro_f1"] for s in subjects], dtype=float)
    reference = np.asarray([control[s]["corrected_macro_f1"] for s in subjects], dtype=float)
    delta = scores - reference
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(subjects), size=(20000, len(subjects)))
    return {
        "subjects": subjects,
        "n_subjects": len(subjects),
        "mean_fold_scale_macro_f1": float(scores.mean()),
        "mean_matched_corrected_zscore_macro_f1": float(reference.mean()),
        "mean_paired_difference": float(delta.mean()),
        "positive_subjects": int((delta > 0).sum()),
        "score_mean_ci95_descriptive": np.quantile(scores[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        "paired_mean_ci95_descriptive": np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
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
        raise RuntimeError("unexpected frozen development allocation")
    screen = json.loads(args.corrected_screen.read_text(encoding="utf-8"))
    if screen.get("confirmation_access") is not False or screen.get("n_passing_families") != 0:
        raise RuntimeError("unexpected corrected baseline provenance")

    families = {}
    for family in FAMILIES:
        baseline = screen["families"][family]
        control = {item["subject"]: item for item in baseline["completed_subjects"]}
        baseline_excluded = {item["subject"]: item for item in baseline["ineligible_subjects"]}
        rows, excluded = {}, {}
        for sid in subjects:
            path = args.model_root / family / sid / "summary.json"
            result = json.loads(path.read_text(encoding="utf-8"))
            if result.get("subject") != sid or result.get("family") != family or result.get("amendment_id") != AMENDMENT:
                raise RuntimeError(f"result identity mismatch: {path}")
            if result["status"] == "ineligible":
                if sid not in baseline_excluded or result["class_counts"] != baseline_excluded[sid]["class_counts"]:
                    raise RuntimeError(f"ineligible class-count mismatch: {path}")
                excluded[sid] = result["class_counts"]
            elif result["status"] == "complete":
                if sid not in control or result["class_counts"] != control[sid]["class_counts"]:
                    raise RuntimeError(f"eligible class-count mismatch: {path}")
                if len(result["labels"]) != 28 or len(result["predictions"]) != 28 or len(result["folds"]) != 4:
                    raise RuntimeError(f"incomplete trial coverage: {path}")
                rows[sid] = result
            else:
                raise RuntimeError(f"incomplete model result: {path}")
        if set(rows) != set(control) or set(excluded) != set(baseline_excluded):
            raise RuntimeError(f"subject eligibility mismatch: {family}")
        overall = describe(rows, control, 20260926 + len(family))
        pilot = describe({s: r for s, r in rows.items() if s in PILOT}, control, 20260927 + len(family))
        remaining = describe({s: r for s, r in rows.items() if s not in PILOT}, control, 20260928 + len(family))
        families[family] = {
            "overall": overall,
            "previously_probed_three": pilot,
            "remaining_development": remaining,
            "clean_prerequisite_pass": overall["mean_fold_scale_macro_f1"] >= 0.55,
            "excluded_class_counts": excluded,
            "subject_rows": {
                s: {
                    "macro_f1": r["macro_f1"], "accuracy": r["accuracy"],
                    "class_counts": r["class_counts"], "labels": r["labels"],
                    "predictions": r["predictions"],
                    "train_fold_rms_uv": [fold["train_fold_rms_uv"] for fold in r["folds"]],
                }
                for s, r in rows.items()
            },
        }
    passing = [family for family, row in families.items() if row["clean_prerequisite_pass"]]
    payload = {
        "amendment_id": AMENDMENT,
        "stage": "FACED corrected-cache full-development clean-only amplitude-scale screen",
        "subjects": subjects,
        "confirmation_access": False,
        "families": families,
        "passing_families": passing,
        "n_passing_families": len(passing),
        "advance_to_denoising_development_grid": len(passing) >= 3,
        "note": "Development-only; strict four-family clean prerequisite unchanged.",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# FACED corrected-cache fold-RMS clean-waveform development screen", "",
        "Only the train-fold scaling changes; the same subjects, folds, models, seeds and fixed epochs are used. This is exploratory development, not external confirmation.", "",
        "| Family | Group | N | Fold-RMS macro-F1 | Corrected z-score baseline | Paired difference |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for family, item in families.items():
        for key, label in (("previously_probed_three", "previously probed"), ("remaining_development", "remaining development"), ("overall", "all development")):
            row = item[key]
            lines.append(
                f"| {family} | {label} | {row['n_subjects']} | "
                f"{row['mean_fold_scale_macro_f1']:.4f} | "
                f"{row['mean_matched_corrected_zscore_macro_f1']:.4f} | "
                f"{row['mean_paired_difference']:+.4f} |"
            )
    lines.extend([
        "", f"Unchanged >=0.55 clean prerequisite: {len(passing)}/4 families; "
        f"advance to development denoising grid: {'YES' if len(passing) >= 3 else 'NO'}.",
        "No FACED confirmation or reserve subject was accessed.", "",
    ])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
