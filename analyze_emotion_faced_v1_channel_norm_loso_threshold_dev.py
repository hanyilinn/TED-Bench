#!/usr/bin/env python3
"""Subject-disjoint threshold calibration on existing FACED development predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


PLAN_ID = "emotion_faced_v1_channel_norm_loso_threshold_dev_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(labels: list[int], probabilities: list[float], threshold: float) -> float:
    predictions = (np.asarray(probabilities) > threshold).astype(int)
    return float(f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0))


def bootstrap_ci(values: list[float], seed: int) -> list[float]:
    x = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(20000, len(x)))].mean(axis=1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def choose_threshold(items: list[dict], thresholds: list[float]) -> tuple[float, dict]:
    means = {t: float(np.mean([score(row["labels"], row["probability_positive"], t)
                               for row in items])) for t in thresholds}
    selected = sorted(thresholds, key=lambda t: (-means[t], abs(t - 0.5), t))[0]
    return selected, {str(t): means[t] for t in thresholds}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--extraction-root", type=Path, required=True)
    parser.add_argument("--channel-summary", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    prior = json.loads(args.channel_summary.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    thresholds = [float(x) for x in plan["candidate_thresholds"]]
    if (plan.get("plan_id") != PLAN_ID or plan.get("confirmation_access") is not False
            or plan.get("families") != list(FAMILIES)
            or plan.get("snapshot_multiplier") != 2
            or thresholds != [0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
            or len(subjects) != 20 or len(set(subjects)) != 20):
        raise RuntimeError("plan/allocation mismatch")
    families = {}
    subject_rows = []
    extraction_hashes = {}
    for family_index, family in enumerate(FAMILIES):
        rows = []
        for subject in subjects:
            path = args.extraction_root / family / f"{subject}.json"
            extraction_hashes[f"{family}/{subject}"] = sha256(path)
            row = json.loads(path.read_text(encoding="utf-8"))
            if (row.get("plan_id") != PLAN_ID or row.get("family") != family
                    or row.get("subject") != subject or row.get("confirmation_access") is not False):
                raise RuntimeError(f"extraction identity mismatch: {family}/{subject}")
            if row["status"] == "ineligible":
                continue
            if row["status"] != "complete":
                raise RuntimeError(f"nonterminal extraction: {family}/{subject}")
            labels = row["labels"]
            probabilities = row["probability_positive"]
            if (len(labels) != 28 or len(probabilities) != 28
                    or set(labels) != {0, 1}
                    or any(not 0 <= p <= 1 for p in probabilities)
                    or row["predictions_at_0_5"]
                    != (np.asarray(probabilities) > 0.5).astype(int).tolist()
                    or abs(score(labels, probabilities, 0.5) - row["saved_channel_norm_macro_f1"]) > 1e-10):
                raise RuntimeError(f"probability/score parity failed: {family}/{subject}")
            rows.append(row)
        expected = 18 if family.startswith("V") else 16
        if len(rows) != expected:
            raise RuntimeError(f"eligibility changed: {family}")
        calibrated = []
        baselines = []
        deltas = []
        chosen = []
        for target in rows:
            others = [row for row in rows if row["subject"] != target["subject"]]
            if len(others) != expected - 1:
                raise RuntimeError(f"target separation failed: {family}/{target['subject']}")
            threshold, other_means = choose_threshold(others, thresholds)
            target_score = score(target["labels"], target["probability_positive"], threshold)
            baseline = score(target["labels"], target["probability_positive"], 0.5)
            calibrated.append(target_score)
            baselines.append(baseline)
            deltas.append(target_score - baseline)
            chosen.append(threshold)
            subject_rows.append({"family": family, "subject": target["subject"],
                                 "threshold_selected_without_target_labels": threshold,
                                 "other_subject_training_means_by_threshold": other_means,
                                 "macro_f1_crossfit_threshold": target_score,
                                 "macro_f1_baseline_0_5": baseline,
                                 "paired_delta": target_score - baseline})
        final_threshold, full_dev_means = choose_threshold(rows, thresholds)
        family_data = {
            "n": expected,
            "baseline_channel_norm_mean_macro_f1": float(np.mean(baselines)),
            "crossfit_threshold_mean_macro_f1": float(np.mean(calibrated)),
            "paired_mean_delta": float(np.mean(deltas)),
            "paired_positive_subjects": int(sum(d > 1e-12 for d in deltas)),
            "crossfit_descriptive_subject_bootstrap_95ci": bootstrap_ci(calibrated, 20260927 + family_index * 2),
            "delta_descriptive_subject_bootstrap_95ci": bootstrap_ci(deltas, 20260928 + family_index * 2),
            "loso_threshold_counts": {str(k): v for k, v in sorted(Counter(chosen).items())},
            "all_development_selected_threshold_if_progresses": final_threshold,
            "all_development_means_by_threshold_for_selection_only": full_dev_means,
            "clean_gate_pass": bool(np.mean(calibrated) >= 0.55),
        }
        if abs(family_data["baseline_channel_norm_mean_macro_f1"] - prior["families"][family]["channel_norm_mean"]) > 1e-10:
            raise RuntimeError(f"prior channel-norm control mismatch: {family}")
        families[family] = family_data
    passing = [f for f in FAMILIES if families[f]["clean_gate_pass"]]
    payload = {"plan_id": PLAN_ID, "status": "completed_development_only",
               "plan_sha256": sha256(args.plan), "allocation_sha256": sha256(args.allocation),
               "channel_summary_sha256": sha256(args.channel_summary),
               "extraction_sha256": extraction_hashes,
               "families": families, "subjects": subject_rows,
               "n_scheduled_subject_family_jobs": len(extraction_hashes),
               "n_eligible_subject_family_jobs": len(subject_rows),
               "passing_families": passing,
               "advance_to_separately_frozen_development_denoising_grid": len(passing) >= 3,
               "confirmation_access": False}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED channel-normalization leave-one-subject-out threshold screen", "",
             "Frozen channel-normalized 2x development checkpoints were used to reconstruct held-out",
             "trial probabilities. For each target participant, one family-specific",
             "decision threshold was chosen from the OTHER eligible development",
             "participants only; the target's 28 held-out-video labels never selected",
             "its threshold. This remains exploratory model selection, not an",
             "independent FACED confirmation or a denoising result.", "",
             "| Family | Eligible n | Channel-norm 2x at 0.5 | Cross-fit threshold | Paired change | Clean >=0.55 |",
             "|---|---:|---:|---:|---:|:---:|"]
    for family in FAMILIES:
        f = families[family]
        lines.append(f"| {family} | {f['n']} | {f['baseline_channel_norm_mean_macro_f1']:.4f} | "
                     f"{f['crossfit_threshold_mean_macro_f1']:.4f} | {f['paired_mean_delta']:+.4f} | "
                     f"{'yes' if f['clean_gate_pass'] else 'no'} |")
    lines += ["", f"Unchanged >=3/4 clean-carrier prerequisite: **{'PASS' if len(passing) >= 3 else 'FAIL'} ({len(passing)}/4)**.",
              "The all-development thresholds in summary.json are candidates for",
              "future freezing only if the cross-fitted progression gate passes.",
              "No confirmation or reserve EEG/ratings were accessed, and no model was retrained.", "",
              "The subject-disjoint selection rule follows the model-evaluation",
              "procedure in [Kassis et al., *Scientific Agent Skills* (2026)](https://doi.org/10.48550/arXiv.2609.00065).", ""]
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": payload["status"], "passing": passing,
                      "advance": payload["advance_to_separately_frozen_development_denoising_grid"],
                      "eligible_jobs": len(subject_rows)}, indent=2))


if __name__ == "__main__":
    main()
