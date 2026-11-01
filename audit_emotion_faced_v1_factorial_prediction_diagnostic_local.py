#!/usr/bin/env python3
"""Independently audit the copied FACED factorial prediction diagnosis."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
CONFIGS = ("z_segment", "z_trial", "rms_segment", "rms_trial")


def close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-12


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--factorial", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    diagnosis = json.loads(args.diagnostic.read_text(encoding="utf-8"))
    factorial = json.loads(args.factorial.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    development = set(allocation["development_subjects"])
    confirmation = set(allocation["confirmation_subjects"])
    reserve = set(allocation["reserve_subjects"])
    if (len(development) != 20 or development & (confirmation | reserve)
            or diagnosis["analysis_id"] != "emotion_faced_v1_factorial_prediction_diagnostic_20260927"
            or diagnosis["source_file_count"] != 320
            or diagnosis["confirmation_access"] is not False
            or set(diagnosis["families"]) != set(FAMILIES)):
        raise RuntimeError("allocation or diagnostic identity mismatch")
    for family in FAMILIES:
        if set(diagnosis["families"][family]) != set(CONFIGS) | {"paired_trial_vs_segment"}:
            raise RuntimeError(f"diagnostic cell set mismatch: {family}")
        for config in CONFIGS:
            cell = diagnosis["families"][family][config]
            original = factorial["families"][family]["cells"][config]
            if set(cell["subjects"]) != development:
                raise RuntimeError(f"nondevelopment subject or missing cell: {family}/{config}")
            eligible = {sid: row for sid, row in cell["subjects"].items()
                        if row["status"] == "complete"}
            ineligible = {sid: row for sid, row in cell["subjects"].items()
                          if row["status"] == "ineligible"}
            if (set(eligible) != set(original["scores"])
                    or set(ineligible) != set(original["ineligible"])
                    or cell["summary"]["n_eligible"] != len(eligible)
                    or set(cell["summary"]["ineligible_subjects"]) != set(ineligible)):
                raise RuntimeError(f"eligibility discrepancy: {family}/{config}")
            for sid, row in eligible.items():
                tp, tn, fp, fn = (row[k] for k in
                                  ("true_positives", "true_negatives",
                                   "false_positives", "false_negatives"))
                f1_1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
                f1_0 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
                if (tp + tn + fp + fn != 28
                        or not close(row["macro_f1"], original["scores"][sid]["macro_f1"])
                        or not close(row["macro_f1"], (f1_0 + f1_1) / 2)
                        or not close(row["true_positive_fraction"], (tp + fn) / 28)
                        or not close(row["predicted_positive_fraction"], (tp + fp) / 28)
                        or not close(row["abs_prevalence_error"], abs(fp - fn) / 28)
                        or row["single_class_predictions"] != ((tp + fp) in (0, 28))):
                    raise RuntimeError(f"individual confusion/metric mismatch: {family}/{config}/{sid}")
            summary = cell["summary"]
            checks = {
                "mean_macro_f1": mean(row["macro_f1"] for row in eligible.values()),
                "mean_train_majority_macro_f1": mean(
                    row["train_majority_macro_f1"] for row in eligible.values()),
                "mean_abs_prevalence_error": mean(
                    row["abs_prevalence_error"] for row in eligible.values()),
                "mean_true_positive_fraction": mean(
                    row["true_positive_fraction"] for row in eligible.values()),
                "mean_predicted_positive_fraction": mean(
                    row["predicted_positive_fraction"] for row in eligible.values()),
            }
            if any(not close(summary[k], v) for k, v in checks.items()):
                raise RuntimeError(f"aggregate mean mismatch: {family}/{config}")
            if (summary["participants_above_train_majority"] != sum(
                    row["macro_f1"] > row["train_majority_macro_f1"]
                    for row in eligible.values())
                    or summary["single_class_prediction_participants"] != sum(
                        row["single_class_predictions"] for row in eligible.values())):
                raise RuntimeError(f"aggregate counts mismatch: {family}/{config}")
            for key, value in summary["pooled_confusion_counts_descriptive_only"].items():
                if value != sum(row[key] for row in eligible.values()):
                    raise RuntimeError(f"pooled confusion mismatch: {family}/{config}/{key}")
            if not close(summary["mean_macro_f1"], original["macro_f1"]["mean"]):
                raise RuntimeError(f"original factorial summary mismatch: {family}/{config}")
        for normalizer in ("z", "rms"):
            pair = diagnosis["families"][family]["paired_trial_vs_segment"][normalizer]
            left = diagnosis["families"][family][f"{normalizer}_segment"]["subjects"]
            right = diagnosis["families"][family][f"{normalizer}_trial"]["subjects"]
            ids = [sid for sid in development if left[sid]["status"] == "complete"]
            if pair["n_subjects"] != len(ids):
                raise RuntimeError(f"paired n mismatch: {family}/{normalizer}")
            expected = {
                "mean_trial_minus_segment_macro_f1": mean(
                    right[s]["macro_f1"] - left[s]["macro_f1"] for s in ids),
                "mean_trial_minus_segment_abs_prevalence_error": mean(
                    right[s]["abs_prevalence_error"] - left[s]["abs_prevalence_error"]
                    for s in ids),
                "single_class_resolved_by_trial": sum(
                    left[s]["single_class_predictions"] and not right[s]["single_class_predictions"]
                    for s in ids),
                "single_class_new_with_trial": sum(
                    not left[s]["single_class_predictions"] and right[s]["single_class_predictions"]
                    for s in ids),
            }
            if any(not close(pair[k], v) for k, v in expected.items()):
                raise RuntimeError(f"paired contrast mismatch: {family}/{normalizer}")
    report = {
        "status": "PASS: copied diagnostic arithmetic, allocation, and original factorial-score consistency",
        "scope_limit": "Does not inspect individual remote source files, training dynamics, EEG fidelity, or FACED confirmation data.",
        "diagnostic_sha256": hashlib.sha256(args.diagnostic.read_bytes()).hexdigest(),
        "checked_subject_config_family_files": 320,
        "confirmation_access": False,
    }
    if args.output.exists():
        raise FileExistsError("refusing to overwrite local audit")
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
