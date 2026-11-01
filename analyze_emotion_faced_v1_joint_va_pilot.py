#!/usr/bin/env python3
"""Aggregate the predeclared FACED joint-V/A development pilot gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


PLAN_ID = "emotion_faced_v1_joint_va_pilot_20260927"
DECODERS = ("TSception", "DeepConvNet")
ENDPOINTS = ("V", "A")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = plan["pilot_subjects"]
    if (plan.get("plan_id") != PLAN_ID or plan.get("confirmation_access") is not False
            or subjects != ["sub-000", "sub-001", "sub-041"]
            or not set(subjects) <= set(allocation["development_subjects"])
            or set(subjects) & (set(allocation["confirmation_subjects"])
                                | set(allocation["reserve_subjects"]))):
        raise RuntimeError("plan/allocation guard failed")
    gate = plan["pilot_gate"]
    if gate != {"minimum_passing_families": 3,
                "minimum_joint_clean_macro_f1": 0.55,
                "minimum_paired_gain": 0.03,
                "minimum_positive_subjects_of_three": 2}:
        raise RuntimeError("unexpected pilot gate values")

    subject_rows = []
    for decoder in DECODERS:
        for sid in subjects:
            labels = {endpoint: np.full(28, -1, dtype=np.int64) for endpoint in ENDPOINTS}
            predictions = {
                endpoint: {arm: np.full(28, -1, dtype=np.int64)
                           for arm in ("joint", f"{endpoint}_only_sham")}
                for endpoint in ENDPOINTS
            }
            cache_hash = None
            fold_seed = None
            for fold in range(4):
                path = args.model_root / decoder / sid / f"fold{fold}.json"
                record = json.loads(path.read_text(encoding="utf-8"))
                if (record.get("status") != "complete" or record.get("plan_id") != PLAN_ID
                        or record.get("decoder") != decoder or record.get("subject") != sid
                        or record.get("fold") != fold):
                    raise RuntimeError(f"fold provenance failed: {path}")
                if cache_hash is None:
                    cache_hash = record["cache_sha256"]
                    fold_seed = record["fold_seed"]
                elif cache_hash != record["cache_sha256"] or fold_seed != record["fold_seed"]:
                    raise RuntimeError(f"inconsistent cache/split across folds: {decoder}/{sid}")
                train_idx = np.asarray(record["train_idx"], dtype=np.int64)
                test_idx = np.asarray(record["test_idx"], dtype=np.int64)
                if (len(set(train_idx) & set(test_idx)) != 0
                        or len(set(train_idx) | set(test_idx)) != 28
                        or len(test_idx) != 7):
                    raise RuntimeError(f"invalid whole-video fold: {path}")
                for endpoint in ENDPOINTS:
                    truth = np.asarray(record[f"labels_{endpoint}_test"], dtype=np.int64)
                    if np.any(labels[endpoint][test_idx] != -1) or len(truth) != len(test_idx):
                        raise RuntimeError(f"duplicate/missing held-out video: {path}")
                    labels[endpoint][test_idx] = truth
                    for arm in predictions[endpoint]:
                        key = f"test_predictions_{endpoint}"
                        pred = record["arms"][arm][key]
                        if pred is None or len(pred) != len(test_idx):
                            raise RuntimeError(f"missing {endpoint}/{arm} predictions: {path}")
                        predictions[endpoint][arm][test_idx] = np.asarray(pred, dtype=np.int64)
            for endpoint in ENDPOINTS:
                if np.any(labels[endpoint] < 0) or any(np.any(p < 0) for p in predictions[endpoint].values()):
                    raise RuntimeError(f"incomplete prediction coverage: {decoder}/{sid}/{endpoint}")
                joint = float(f1_score(labels[endpoint], predictions[endpoint]["joint"],
                                       average="macro", zero_division=0))
                control = float(f1_score(labels[endpoint],
                                         predictions[endpoint][f"{endpoint}_only_sham"],
                                         average="macro", zero_division=0))
                subject_rows.append({
                    "family": f"{endpoint}_{'TS' if decoder == 'TSception' else 'DC'}",
                    "endpoint": endpoint, "decoder": decoder, "subject": sid,
                    "cache_sha256": cache_hash, "fold_seed": fold_seed,
                    "n_video_trials": 28,
                    "joint_macro_f1": joint, "single_sham_macro_f1": control,
                    "paired_gain": joint - control,
                    "labels": labels[endpoint].tolist(),
                    "joint_predictions": predictions[endpoint]["joint"].tolist(),
                    "single_sham_predictions": predictions[endpoint][f"{endpoint}_only_sham"].tolist(),
                })

    family_rows = []
    for family in ("V_TS", "A_TS", "V_DC", "A_DC"):
        rows = [row for row in subject_rows if row["family"] == family]
        if len(rows) != 3 or {row["subject"] for row in rows} != set(subjects):
            raise RuntimeError(f"missing subject row for {family}")
        joint_mean = float(np.mean([row["joint_macro_f1"] for row in rows]))
        control_mean = float(np.mean([row["single_sham_macro_f1"] for row in rows]))
        paired_gain = float(np.mean([row["paired_gain"] for row in rows]))
        positive = sum(row["paired_gain"] > 0 for row in rows)
        passes = (joint_mean >= gate["minimum_joint_clean_macro_f1"]
                  and paired_gain >= gate["minimum_paired_gain"]
                  and positive >= gate["minimum_positive_subjects_of_three"])
        family_rows.append({
            "family": family, "n_subjects": 3,
            "joint_clean_macro_f1_mean": joint_mean,
            "single_sham_clean_macro_f1_mean": control_mean,
            "paired_gain_mean": paired_gain,
            "positive_subjects": positive,
            "pilot_family_pass": passes,
        })
    n_pass = sum(row["pilot_family_pass"] for row in family_rows)
    advance = n_pass >= gate["minimum_passing_families"]
    result = {
        "plan_id": PLAN_ID, "stage": "development_only_pilot",
        "confirmation_access": False, "all_24_fold_jobs_complete": True,
        "subject_rows": subject_rows, "family_rows": family_rows,
        "pilot_gate": gate, "passing_families": n_pass,
        "advance_to_full_development": advance,
        "deap_strict_gate_unchanged": "FAIL 1/4",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED joint-V/A waveform clean-carrier pilot",
             "", "Development-only: same three repeatedly examined subjects; no new independent cohort.",
             "All 24 subject × decoder × fold jobs completed. Each job compared a four-logit joint V/A model with same-initialization, same-fold single-endpoint sham models.",
             "", "| Family | Joint clean macro-F1 | Matched single-task sham | Paired gain | Positive subjects | Fixed pilot gate |",
             "|---|---:|---:|---:|---:|:---:|"]
    for row in family_rows:
        lines.append(
            f"| {row['family']} | {row['joint_clean_macro_f1_mean']:.4f} | "
            f"{row['single_sham_clean_macro_f1_mean']:.4f} | "
            f"{row['paired_gain_mean']:+.4f} | {row['positive_subjects']}/3 | "
            f"{'pass' if row['pilot_family_pass'] else 'fail'} |"
        )
    lines.extend(["", f"The predeclared joint pilot gate passes **{n_pass}/4** families and "
                  f"**{'ADVANCES' if advance else 'FAILS'}** its >=3/4 progression requirement.",
                  "No artifact/SNR/denoiser grid or confirmation access is justified by this pilot alone.",
                  "The original DEAP strict confirmation remains FAIL 1/4. Repeated-development scores are descriptive, not confirmatory statistics.", ""])
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"passing_families": n_pass,
                      "advance_to_full_development": advance,
                      "family_rows": family_rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
