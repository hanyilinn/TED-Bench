#!/usr/bin/env python3
"""Evidence-bounded failure diagnosis for the FACED decoder development screens."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--within-summary", type=Path, required=True)
    p.add_argument("--cross-summary", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    within = json.loads(args.within_summary.read_text(encoding="utf-8"))
    cross = json.loads(args.cross_summary.read_text(encoding="utf-8"))
    out = {"stage": "FACED development-only methodological diagnosis",
           "confirmation_access": False, "families": {}}
    for family in FAMILIES:
        base = within["families"][family]
        rows = base["subject_rows"]
        scores = np.asarray([r["macro_f1"] for r in rows.values()], dtype=float)
        majority = np.asarray([r["majority_macro_f1"] for r in rows.values()], dtype=float)
        early = np.asarray([epoch for r in rows.values() for epoch in r["best_epochs"]], dtype=int)
        minority = np.asarray([min(r["class_counts"]) for r in rows.values()], dtype=int)
        pred_minority = np.asarray([min(r["pred_counts"]) for r in rows.values()], dtype=int)
        out["families"][family] = {
            "n_eligible_subjects": len(rows),
            "n_excluded_subjects": len(base["excluded"]),
            "mean_clean_macro_f1": float(scores.mean()),
            "mean_majority_macro_f1": float(majority.mean()),
            "mean_model_minus_majority": float((scores - majority).mean()),
            "subjects_model_above_majority": int((scores > majority).sum()),
            "subjects_prediction_min_class_lt4": int((pred_minority < 4).sum()),
            "median_true_minority_trials": float(np.median(minority)),
            "range_true_minority_trials": [int(minority.min()), int(minority.max())],
            "median_best_epoch": float(np.median(early)),
            "selected_epochs_le3_fraction": float((early <= 3).mean()),
            "selected_epochs_le10_fraction": float((early <= 10).mean()),
            "crosssubject_clean_only_mean": cross["arms"]["clean"]["families"][family]["mean_clean_macro_f1"],
            "crosssubject_augmented_mean": cross["arms"]["augmented"]["families"][family]["mean_clean_macro_f1"],
        }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "diagnostic.json").write_text(json.dumps(out, indent=2) + "\n")
    lines = ["# FACED decoder failure diagnosis (development only)", "",
             "The clean ≥0.55 requirement is unmet in all four decoder/endpoint families. "
             "These diagnostics describe possible mechanisms; they do not establish causality or authorize confirmation access.", "",
             "| Family | Eligible | Clean−majority | Model > majority | Collapsed predictions (<4 in one class) | Median selected epoch | ≤3-epoch selections |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for family in FAMILIES:
        r = out["families"][family]
        lines.append(f"| {family} | {r['n_eligible_subjects']}/20 | "
                     f"{r['mean_model_minus_majority']:+.4f} | "
                     f"{r['subjects_model_above_majority']}/{r['n_eligible_subjects']} | "
                     f"{r['subjects_prediction_min_class_lt4']}/{r['n_eligible_subjects']} | "
                     f"{r['median_best_epoch']:.1f} | "
                     f"{r['selected_epochs_le3_fraction']:.1%} |")
    lines.extend(["", "## Interpretation", "",
                  "- Strength: trials, not 4-second segments, define within-subject outer folds; the cross-subject control holds out whole participants. Both V and A use actual self-report ratings.",
                  "- Critical current limitation: no family reaches the prespecified clean-task threshold; denoising improvements cannot rescue a nonviable carrier and the unopened confirmation set must not be used for tuning.",
                  "- Alternative explanations to test: tiny inner-validation trial counts can destabilize checkpoint selection; severe label imbalance excludes some subjects; the current architecture may collapse toward one class; subject-specific response variability may limit transfer. Descriptive associations here cannot distinguish these causes.",
                  "- Planned bounded adjustment: compare a fixed epoch trained on the full outer-training trials against the current inner-validation early stopping. Freeze the epoch using development validation histories only, retain the same trial-level outer folds, and keep both positive and negative results.",
                  "- Construct-validity safeguard: do not replace self-reported emotion with stimulus-assigned labels or split adjacent segments from one video across train and test merely to raise accuracy.",
                  "", "## Procedural method reference", "",
                  "Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). "
                  "Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. "
                  "arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065", ""])
    (args.output_root / "DIAGNOSIS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[diagnosis] wrote {args.output_root / 'DIAGNOSIS.md'}", flush=True)


if __name__ == "__main__":
    main()
