#!/usr/bin/env python3
"""Read-only, post-hoc diagnosis of saved FACED factorial test predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


AMENDMENT = "emotion_faced_v1_corrected_clean_2x2_factorial_20260927"
PLAN = "emotion_faced_v1_factorial_prediction_diagnostic_20260927"
CONFIGS = ("z_segment", "z_trial", "rms_segment", "rms_trial")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def macro_f1(labels: list[int], predictions: list[int]) -> float:
    if len(labels) != len(predictions) or not labels:
        raise ValueError("label/prediction length mismatch")
    cm = {(a, b): sum(x == a and y == b for x, y in zip(labels, predictions))
          for a in (0, 1) for b in (0, 1)}
    f1 = []
    for target in (0, 1):
        tp = cm[target, target]
        fp = cm[1 - target, target]
        fn = cm[target, 1 - target]
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return mean(f1)


def subject_row(path: Path, sid: str, family: str, config: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (payload.get("amendment_id") != AMENDMENT
            or payload.get("subject") != sid
            or payload.get("family") != family
            or payload.get("config") != config):
        raise RuntimeError(f"saved experiment identity mismatch: {path}")
    status = payload["status"]
    if status == "ineligible":
        if min(payload["class_counts"]) >= 4:
            raise RuntimeError(f"unexpected ineligibility: {path}")
        return {"status": status, "class_counts": payload["class_counts"]}
    if status != "complete":
        raise RuntimeError(f"incomplete subject result: {path}")
    labels = payload["labels"]
    predictions = payload["predictions"]
    if (len(labels) != 28 or len(predictions) != 28
            or set(labels) != {0, 1}
            or not set(predictions) <= {0, 1}
            or [labels.count(0), labels.count(1)] != payload["class_counts"]
            or min(payload["class_counts"]) < 4):
        raise RuntimeError(f"label/prediction geometry mismatch: {path}")
    if abs(macro_f1(labels, predictions) - payload["macro_f1"]) > 1e-12:
        raise RuntimeError(f"saved macro-F1 mismatch: {path}")
    baseline = [-1] * 28
    coverage = [0] * 28
    if len(payload["folds"]) != 4:
        raise RuntimeError(f"expected four video folds: {path}")
    for fold in payload["folds"]:
        train = fold["train_idx"]
        test = fold["test_idx"]
        if (not test or set(train) & set(test) or set(train) | set(test) != set(range(28))
                or fold["test_predictions"] != [predictions[i] for i in test]):
            raise RuntimeError(f"fold coverage or held-out predictions mismatch: {path}")
        # Tie breaks to 0; class choice uses training-video labels only.
        train_positive = sum(labels[i] for i in train)
        majority = 1 if train_positive > len(train) - train_positive else 0
        for idx in test:
            coverage[idx] += 1
            baseline[idx] = majority
    if coverage != [1] * 28 or -1 in baseline:
        raise RuntimeError(f"outer test coverage mismatch: {path}")
    actual_positive = sum(labels)
    predicted_positive = sum(predictions)
    return {
        "status": status,
        "class_counts": payload["class_counts"],
        "labels_sha256": hashlib.sha256(json.dumps(labels).encode()).hexdigest(),
        "macro_f1": payload["macro_f1"],
        "train_majority_macro_f1": macro_f1(labels, baseline),
        "true_positive_fraction": actual_positive / 28,
        "predicted_positive_fraction": predicted_positive / 28,
        "abs_prevalence_error": abs(predicted_positive - actual_positive) / 28,
        "single_class_predictions": predicted_positive in (0, 28),
        "true_positives": sum(a == 1 and b == 1 for a, b in zip(labels, predictions)),
        "true_negatives": sum(a == 0 and b == 0 for a, b in zip(labels, predictions)),
        "false_positives": sum(a == 0 and b == 1 for a, b in zip(labels, predictions)),
        "false_negatives": sum(a == 1 and b == 0 for a, b in zip(labels, predictions)),
    }


def summarize(rows: dict[str, dict]) -> dict:
    eligible = [row for row in rows.values() if row["status"] == "complete"]
    ineligible = [sid for sid, row in rows.items() if row["status"] == "ineligible"]
    if not eligible:
        raise RuntimeError("no eligible participants")
    return {
        "n_eligible": len(eligible),
        "ineligible_subjects": ineligible,
        "mean_macro_f1": mean(row["macro_f1"] for row in eligible),
        "mean_train_majority_macro_f1": mean(row["train_majority_macro_f1"] for row in eligible),
        "participants_above_train_majority": sum(
            row["macro_f1"] > row["train_majority_macro_f1"] for row in eligible),
        "single_class_prediction_participants": sum(
            row["single_class_predictions"] for row in eligible),
        "mean_abs_prevalence_error": mean(row["abs_prevalence_error"] for row in eligible),
        "mean_true_positive_fraction": mean(row["true_positive_fraction"] for row in eligible),
        "mean_predicted_positive_fraction": mean(
            row["predicted_positive_fraction"] for row in eligible),
        "pooled_confusion_counts_descriptive_only": {
            key: sum(row[key] for row in eligible)
            for key in ("true_positives", "true_negatives", "false_positives", "false_negatives")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--allocation", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan.get("analysis_id") != PLAN or plan.get("confirmation_access") is not False:
        raise RuntimeError("unexpected diagnostic plan")
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise RuntimeError("unexpected development allocation")
    if args.output_root.exists():
        raise FileExistsError("refusing to overwrite an existing diagnostic")
    data: dict[str, dict] = {}
    source_hashes = []
    for family in FAMILIES:
        data[family] = {}
        reference_labels = {}
        for config in CONFIGS:
            rows = {}
            for sid in subjects:
                path = args.model_root / config / family / sid / "summary.json"
                source_hashes.append((str(path), hashlib.sha256(path.read_bytes()).hexdigest()))
                row = subject_row(path, sid, family, config)
                rows[sid] = row
                if config == CONFIGS[0]:
                    reference_labels[sid] = (row["class_counts"], row.get("labels_sha256"))
                elif (row["class_counts"], row.get("labels_sha256")) != reference_labels[sid]:
                    raise RuntimeError(f"cross-cell labels/class-count mismatch: {family}/{sid}")
            data[family][config] = {"subjects": rows, "summary": summarize(rows)}
        data[family]["paired_trial_vs_segment"] = {}
        for a, b in (("z_segment", "z_trial"), ("rms_segment", "rms_trial")):
            eligible_a = {sid for sid, row in data[family][a]["subjects"].items()
                          if row["status"] == "complete"}
            eligible_b = {sid for sid, row in data[family][b]["subjects"].items()
                          if row["status"] == "complete"}
            if eligible_a != eligible_b:
                raise RuntimeError("paired eligible participant sets differ")
            left, right = data[family][a]["subjects"], data[family][b]["subjects"]
            data[family]["paired_trial_vs_segment"][a.split("_")[0]] = {
                "n_subjects": len(eligible_a),
                "mean_trial_minus_segment_macro_f1": mean(
                    right[sid]["macro_f1"] - left[sid]["macro_f1"] for sid in eligible_a),
                "mean_trial_minus_segment_abs_prevalence_error": mean(
                    right[sid]["abs_prevalence_error"] - left[sid]["abs_prevalence_error"]
                    for sid in eligible_a),
                "single_class_resolved_by_trial": sum(
                    left[sid]["single_class_predictions"] and not right[sid]["single_class_predictions"]
                    for sid in eligible_a),
                "single_class_new_with_trial": sum(
                    not left[sid]["single_class_predictions"] and right[sid]["single_class_predictions"]
                    for sid in eligible_a),
            }
    digest = hashlib.sha256("\n".join(f"{p}\t{h}" for p, h in sorted(source_hashes)).encode()).hexdigest()
    payload = {
        "analysis_id": PLAN,
        "status": "post-hoc descriptive diagnosis only",
        "source_file_count": len(source_hashes),
        "source_hash_list_sha256": digest,
        "independent_unit": "participant",
        "confirmation_access": False,
        "families": data,
    }
    lines = ["# FACED 2×2 factorial held-out-prediction diagnosis", "",
             "Post-hoc, descriptive, development-only; no denoising result, confirmation, or new model selection.", "",
             "| Family | Config | n | Mean macro-F1 | Train-majority macro-F1 | Above baseline | One-class predictions | Mean prevalence error |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for family in FAMILIES:
        for config in CONFIGS:
            row = data[family][config]["summary"]
            lines.append(f"| {family} | {config} | {row['n_eligible']} | "
                         f"{row['mean_macro_f1']:.4f} | "
                         f"{row['mean_train_majority_macro_f1']:.4f} | "
                         f"{row['participants_above_train_majority']}/{row['n_eligible']} | "
                         f"{row['single_class_prediction_participants']}/{row['n_eligible']} | "
                         f"{row['mean_abs_prevalence_error']:.4f} |")
    lines.extend(["", "Trial-minus-segment paired descriptives (same participants; no inferential test):", "",
                  "| Family | Normalizer | Mean F1 difference | Mean prevalence-error difference | Resolved one-class | New one-class |",
                  "|---|---|---:|---:|---:|---:|"])
    for family in FAMILIES:
        for normalizer, row in data[family]["paired_trial_vs_segment"].items():
            lines.append(f"| {family} | {normalizer} | "
                         f"{row['mean_trial_minus_segment_macro_f1']:+.4f} | "
                         f"{row['mean_trial_minus_segment_abs_prevalence_error']:+.4f} | "
                         f"{row['single_class_resolved_by_trial']} | "
                         f"{row['single_class_new_with_trial']} |")
    lines.extend(["", "The baseline is a fold-train-majority constant predictor: no held-out label selects its class.",
                  "All family × config rows and participant-level descriptive values are retained in summary.json.",
                  "Association with class imbalance would not establish a causal failure mechanism.",
                  "The existing 0.55 clean prerequisite and FACED confirmation allocation are unchanged.", ""])
    args.output_root.mkdir(parents=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
