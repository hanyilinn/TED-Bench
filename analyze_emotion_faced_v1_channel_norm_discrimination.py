#!/usr/bin/env python3
"""Descriptive ROC/Brier audit of frozen FACED development probabilities."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
PLAN_ID = "emotion_faced_v1_channel_norm_loso_threshold_dev_20260927"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--extraction-root", type=Path, required=True)
    parser.add_argument("--threshold-summary", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    threshold_summary = json.loads(args.threshold_summary.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if (len(subjects) != 20 or len(set(subjects)) != 20
            or threshold_summary["plan_id"] != PLAN_ID
            or threshold_summary["confirmation_access"] is not False):
        raise RuntimeError("development identity mismatch")
    rows = []
    family_results = {}
    for family in FAMILIES:
        aucs = []
        briers = []
        baseline_briers = []
        for subject in subjects:
            path = args.extraction_root / family / f"{subject}.json"
            if sha256(path) != threshold_summary["extraction_sha256"][f"{family}/{subject}"]:
                raise RuntimeError(f"extraction hash mismatch: {family}/{subject}")
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["plan_id"] != PLAN_ID or row["family"] != family or row["subject"] != subject:
                raise RuntimeError(f"extraction identity mismatch: {family}/{subject}")
            if row["status"] == "ineligible":
                continue
            if row["status"] != "complete":
                raise RuntimeError(f"nonterminal extraction: {family}/{subject}")
            y = np.asarray(row["labels"], dtype=np.int64)
            p = np.asarray(row["probability_positive"], dtype=np.float64)
            if (y.shape != (28,) or p.shape != (28,) or set(y) != {0, 1}
                    or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
                raise RuntimeError(f"invalid predictions: {family}/{subject}")
            auc = float(roc_auc_score(y, p))
            brier = float(brier_score_loss(y, p))
            null_brier = float(brier_score_loss(y, np.full(28, y.mean())))
            rows.append({"family": family, "subject": subject,
                         "n_positive_videos": int(y.sum()), "roc_auc": auc,
                         "brier": brier, "subject_prevalence_null_brier": null_brier})
            aucs.append(auc)
            briers.append(brier)
            baseline_briers.append(null_brier)
        expected = 18 if family.startswith("V") else 16
        if len(aucs) != expected:
            raise RuntimeError(f"eligibility mismatch: {family}")
        family_results[family] = {
            "n": expected,
            "mean_subject_roc_auc": float(np.mean(aucs)),
            "median_subject_roc_auc": float(np.median(aucs)),
            "subjects_auc_above_0_5": int(sum(a > 0.5 for a in aucs)),
            "mean_brier": float(np.mean(briers)),
            "mean_subject_prevalence_null_brier": float(np.mean(baseline_briers)),
            "mean_brier_improvement_over_prevalence_null": float(np.mean(np.asarray(baseline_briers) - np.asarray(briers))),
        }
    output = {"status": "descriptive_development_only", "plan_id": PLAN_ID,
              "threshold_summary_sha256": sha256(args.threshold_summary),
              "allocation_sha256": sha256(args.allocation),
              "families": family_results, "subjects": rows,
              "confirmation_access": False, "reserve_access": False,
              "clean_gate_unchanged": threshold_summary["passing_families"] == []}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED channel-normalization score discrimination (descriptive)", "",
             "All 68 eligible development subject-family held-out-video probability vectors",
             "were used without retraining or threshold tuning. ROC AUC asks whether positive",
             "videos rank above negative ones within each subject; it does not establish",
             "the 0.55 macro-F1 carrier prerequisite or any denoising effect.", "",
             "| Family | Eligible n | Mean subject AUC | Subjects AUC > 0.5 | Mean Brier | Mean subject-prevalence null Brier |",
             "|---|---:|---:|---:|---:|---:|"]
    for family in FAMILIES:
        r = family_results[family]
        lines.append(f"| {family} | {r['n']} | {r['mean_subject_roc_auc']:.4f} | "
                     f"{r['subjects_auc_above_0_5']}/{r['n']} | {r['mean_brier']:.4f} | "
                     f"{r['mean_subject_prevalence_null_brier']:.4f} |")
    lines += ["", "This is post-outcome diagnosis on a repeatedly inspected development cohort.",
              "The subject-prevalence null is an in-sample descriptive comparator, not a deployable predictor.",
              "No confirmation or reserve data were opened; the FACED clean gate remains 0/4",
              "and the independent DEAP strict gate remains 1/4.", ""]
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": output["status"], "families": family_results}, indent=2))


if __name__ == "__main__":
    main()
