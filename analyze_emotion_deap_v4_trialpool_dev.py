#!/usr/bin/env python3
"""Paired subject-level development summary for the v4 trial-pooling screen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SUBJECTS = (0, 14, 16, 30, 1, 5, 9, 13, 17, 21, 25, 29)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--baseline-summary", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline_summary.read_text(encoding="utf-8"))
    baseline_rows = baseline["families"]["A_DC"]["subject_rows"]
    rows = []
    for subject in SUBJECTS:
        path = args.experiment_root / "subject_summaries" / f"sub{subject:02d}.json"
        candidate = json.loads(path.read_text(encoding="utf-8"))
        if candidate["subject"] != subject:
            raise RuntimeError(f"subject mismatch in {path}")
        clean = float(candidate["clean"]["macro_f1"])
        old_clean = float(baseline_rows[str(subject)]["clean"])
        rows.append({
            "subject": subject,
            "candidate_clean": clean,
            "baseline_clean": old_clean,
            "paired_clean_difference": clean - old_clean,
            "candidate_train_partition_variant": float(
                candidate["train_partition_variant"]["macro_f1"]),
            "candidate_variant_degradation": float(
                candidate["variant_degradation"]),
        })
    clean = np.asarray([row["candidate_clean"] for row in rows])
    old = np.asarray([row["baseline_clean"] for row in rows])
    delta = clean - old
    degradation = np.asarray(
        [row["candidate_variant_degradation"] for row in rows])
    result = {
        "experiment_id": "emotion_deap_v4_trialpool_dev_20260926",
        "development_only": True,
        "independent_unit": "subject",
        "n_subjects": len(rows),
        "mean_candidate_clean": float(clean.mean()),
        "mean_baseline_clean": float(old.mean()),
        "mean_paired_clean_difference": float(delta.mean()),
        "positive_clean_difference_subjects": int((delta > 0).sum()),
        "mean_train_partition_variant_degradation": float(degradation.mean()),
        "screen_clean_anchor_met": bool(clean.mean() >= 0.55),
        "screen_variant_degradation_met": bool(degradation.mean() >= 0.03),
        "subjects": rows,
        "limit": "Variant degradation uses training artifact partition, so it is not directly comparable with the frozen v3 test-artifact degradation; no denoised recovery was tested here.",
    }
    out = args.experiment_root / "analysis_dev"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "# DEAP A×DeepConvNet trial-pooling development screen", "",
        "Exploratory only. Twelve previously seen subjects are paired at the subject level.",
        "The candidate changes the training loss, retaining the v2 data split, architecture, optimization settings, and initialization seed.",
        "", "| Metric | Value |", "|---|---:|",
        f"| Candidate clean macro-F1 | {clean.mean():.4f} |",
        f"| Previous clean macro-F1 | {old.mean():.4f} |",
        f"| Paired clean difference | {delta.mean():+.4f} |",
        f"| Subjects with improved clean F1 | {(delta > 0).sum()}/12 |",
        f"| Candidate train-partition variant degradation | {degradation.mean():.4f} |",
        "", "This screen does not measure denoised recovery or provide a new independent confirmation.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
