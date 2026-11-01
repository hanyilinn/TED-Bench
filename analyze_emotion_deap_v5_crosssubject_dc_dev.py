#!/usr/bin/env python3
"""Complete the predeclared 12-subject DEAP A/DeepConvNet v5 screen."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


EXPERIMENT = "emotion_deap_v5_crosssubject_dc_dev_20260926"
SPLITS = {
    0: {"train": (9, 13, 17, 21, 25, 29), "validation": (1, 5),
        "evaluation": (0, 14, 16, 30)},
    1: {"train": (16, 30, 17, 21, 25, 29), "validation": (0, 14),
        "evaluation": (1, 5, 9, 13)},
    2: {"train": (16, 30, 1, 5, 9, 13), "validation": (0, 14),
        "evaluation": (17, 21, 25, 29)},
}
SUBJECTS = tuple(subject for fold in SPLITS.values() for subject in fold["evaluation"])


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment-root", type=Path, required=True)
    p.add_argument("--baseline-summary", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    args = p.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline_summary.read_text(encoding="utf-8"))
    recorded_subjects = [subject for split in protocol["outer_subject_folds"].values()
                         for subject in split["evaluation"]]
    if (protocol.get("experiment_id") != EXPERIMENT
            or len(recorded_subjects) != 12
            or set(recorded_subjects) != set(SUBJECTS)
            or len(SUBJECTS) != 12 or len(set(SUBJECTS)) != 12):
        raise RuntimeError("v5 frozen protocol/subject allocation mismatch")
    for fold_id, split in SPLITS.items():
        saved = protocol["outer_subject_folds"][str(fold_id)]
        if any(saved[key] != list(value) for key, value in split.items()):
            raise RuntimeError(f"v5 frozen fold{fold_id} mismatch")
        if (set(split["train"]) & set(split["evaluation"])
                or set(split["validation"]) & set(split["evaluation"])):
            raise RuntimeError(f"v5 evaluation-subject leakage in fold{fold_id}")
    old = baseline["families"]["A_DC"]["subject_rows"]
    rows = []
    for fold_id, split in SPLITS.items():
        for subject in split["evaluation"]:
            path = args.experiment_root / "subject_summaries" / f"sub{subject:02d}.json"
            result = json.loads(path.read_text(encoding="utf-8"))
            if (result.get("experiment_id") != EXPERIMENT
                    or result.get("development_only") is not True
                    or result.get("subject") != subject
                    or result.get("pretrain_fold_id") != fold_id
                    or result.get("pretrain_subjects") != list(split["train"])
                    or result.get("pretrain_validation_subjects") != list(split["validation"])):
                raise RuntimeError(f"v5 result identity/split mismatch: {path}")
            clean = result["clean"]
            variant = result["train_partition_variant"]
            if (clean["n_trials"] != 40 or variant["n_trials"] != 40
                    or clean["n_segments"] != 600 or variant["n_segments"] != 600
                    or not np.isclose(result["variant_degradation"],
                                      clean["macro_f1"] - variant["macro_f1"])):
                raise RuntimeError(f"v5 metric geometry/arithmetic mismatch: {path}")
            baseline_clean = float(old[str(subject)]["clean"])
            rows.append({"subject": subject, "pretrain_fold_id": fold_id,
                         "baseline_clean": baseline_clean,
                         "candidate_clean": float(clean["macro_f1"]),
                         "paired_clean_difference": float(clean["macro_f1"] - baseline_clean),
                         "candidate_train_partition_variant": float(variant["macro_f1"]),
                         "candidate_variant_degradation": float(result["variant_degradation"]),
                         "result_sha256": digest(path)})
    current = np.asarray([row["candidate_clean"] for row in rows])
    previous = np.asarray([row["baseline_clean"] for row in rows])
    delta = current - previous
    degradation = np.asarray([row["candidate_variant_degradation"] for row in rows])
    rng = np.random.default_rng(20260927)
    draws = rng.integers(0, 12, size=(20000, 12))
    clean_ci = np.quantile(current[draws].mean(axis=1), [0.025, 0.975]).tolist()
    delta_ci = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist()
    clean_ok = bool(current.mean() >= 0.55)
    consistency_ok = bool((delta > 0).sum() >= 8)
    payload = {"experiment_id": EXPERIMENT, "development_only": True,
               "independent_unit": "subject", "n_subjects": len(rows),
               "mean_candidate_clean": float(current.mean()),
               "mean_baseline_clean": float(previous.mean()),
               "mean_paired_clean_difference": float(delta.mean()),
               "positive_clean_difference_subjects": int((delta > 0).sum()),
               "mean_train_partition_variant_degradation": float(degradation.mean()),
               "descriptive_subject_bootstrap_ci95": {"candidate_clean": clean_ci,
                                                       "paired_clean_difference": delta_ci},
               "primary_clean_anchor_met": clean_ok,
               "primary_consistency_met": consistency_ok,
               "advance_to_full_test_artifact_grid": clean_ok and consistency_ok,
               "secondary_variant_degradation_at_least_0_03": bool(degradation.mean() >= 0.03),
               "subjects": rows, "protocol_sha256": digest(args.protocol),
               "baseline_summary_sha256": digest(args.baseline_summary),
               "limit": "Previously used DEAP development subjects; the variant uses train-partition artifact assignment, not the frozen test-artifact grid. No denoised recovery or fresh independent confirmation was measured."}
    output = args.experiment_root / "analysis_dev"
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# DEAP A×DeepConvNet cross-subject initialization development screen", "",
             "All 12 predeclared development subjects are evaluated once, with each target excluded from its pretraining and pretraining-validation subjects. The original v3 decision is unchanged.", "",
             "| Metric | Result |", "|---|---:|",
             f"| Candidate clean macro-F1 | {current.mean():.4f} |",
             f"| Matched prior clean macro-F1 | {previous.mean():.4f} |",
             f"| Paired clean change | {delta.mean():+.4f} |",
             f"| Subjects with positive clean change | {(delta > 0).sum()}/12 |",
             f"| Train-partition variant degradation | {degradation.mean():.4f} |", "",
             f"Frozen primary advancement: **{'PASS' if clean_ok and consistency_ok else 'FAIL'}** (requires mean clean ≥0.55 and ≥8/12 positive paired changes). The ≥0.03 train-partition variant degradation is a secondary screen, not the frozen test-artifact effect.",
             "Descriptive subject-bootstrap intervals and every subject's result are retained in `summary.json`. These previously used subjects cannot provide new independent confirmation.", "",
             "Protocol guidance: Kassis et al., *Scientific Agent Skills* (2026), https://doi.org/10.48550/arXiv.2609.00065. Experimental-design and scientific-critical-thinking procedures informed the full prespecified evaluation and the exploratory/confirmatory boundary; they do not independently validate these scores.", ""]
    report = "\n".join(lines)
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
