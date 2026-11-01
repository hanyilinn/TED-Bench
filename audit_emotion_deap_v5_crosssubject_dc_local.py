#!/usr/bin/env python3
"""Independent local provenance/arithmetic audit of the 12-subject v5 screen."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


EXPERIMENT = "emotion_deap_v5_crosssubject_dc_dev_20260926"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--subject-root", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = json.loads(args.summary.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    report = args.report.read_text(encoding="utf-8")
    require(result["experiment_id"] == protocol["experiment_id"] == EXPERIMENT,
            "experiment identity mismatch")
    require(result["development_only"] is True and result["n_subjects"] == 12,
            "development status or n mismatch")
    require(result["protocol_sha256"] == digest(args.protocol)
            and result["baseline_summary_sha256"] == digest(args.baseline),
            "input hash mismatch")
    recorded_subjects = [subject for split in protocol["outer_subject_folds"].values()
                         for subject in split["evaluation"]]
    require(len(recorded_subjects) == 12, "protocol evaluation count mismatch")
    expected = set(recorded_subjects)
    saved = {row["subject"]: row for row in result["subjects"]}
    require(len(saved) == 12 and set(saved) == expected, "subject coverage mismatch")
    old_rows = baseline["families"]["A_DC"]["subject_rows"]
    clean, previous, degradation = [], [], []
    for subject in sorted(expected):
        row = saved[subject]
        path = args.subject_root / f"sub{subject:02d}.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        fold_id = row["pretrain_fold_id"]
        split = protocol["outer_subject_folds"][str(fold_id)]
        require(subject in split["evaluation"]
                and subject not in split["train"] + split["validation"]
                and raw["pretrain_subjects"] == split["train"]
                and raw["pretrain_validation_subjects"] == split["validation"],
                f"pretraining leakage/provenance mismatch: sub{subject:02d}")
        require(raw["experiment_id"] == EXPERIMENT and raw["subject"] == subject
                and raw["development_only"] is True
                and row["result_sha256"] == digest(path),
                f"subject output mismatch: sub{subject:02d}")
        value = raw["clean"]["macro_f1"]
        old = old_rows[str(subject)]["clean"]
        loss = value - raw["train_partition_variant"]["macro_f1"]
        require(abs(value - row["candidate_clean"]) < 1e-12
                and abs(old - row["baseline_clean"]) < 1e-12
                and abs(loss - row["candidate_variant_degradation"]) < 1e-12,
                f"subject metric mismatch: sub{subject:02d}")
        clean.append(value)
        previous.append(old)
        degradation.append(loss)
    delta = [x - y for x, y in zip(clean, previous)]
    mean_clean = statistics.mean(clean)
    mean_old = statistics.mean(previous)
    mean_delta = statistics.mean(delta)
    n_positive = sum(x > 0 for x in delta)
    mean_degradation = statistics.mean(degradation)
    require(abs(mean_clean - result["mean_candidate_clean"]) < 1e-12
            and abs(mean_old - result["mean_baseline_clean"]) < 1e-12
            and abs(mean_delta - result["mean_paired_clean_difference"]) < 1e-12
            and abs(mean_degradation - result["mean_train_partition_variant_degradation"]) < 1e-12
            and n_positive == result["positive_clean_difference_subjects"],
            "aggregate arithmetic mismatch")
    advance = mean_clean >= 0.55 and n_positive >= 8
    require(result["advance_to_full_test_artifact_grid"] == advance,
            "frozen advancement mismatch")
    require(f"{mean_clean:.4f}" in report and f"{mean_delta:+.4f}" in report,
            "report mismatch")
    payload = {"status": "PASS", "experiment_id": EXPERIMENT,
               "scope": "subject JSON provenance, pretraining-subject disjointness, baseline pairing, arithmetic and fixed progression; does not reevaluate checkpoints or raw EEG",
               "n_subjects": 12, "mean_candidate_clean": mean_clean,
               "mean_baseline_clean": mean_old, "mean_paired_difference": mean_delta,
               "positive_difference_subjects": n_positive,
               "mean_train_partition_variant_degradation": mean_degradation,
               "advance": advance,
               "sha256": {"summary": digest(args.summary), "report": digest(args.report),
                          "baseline": digest(args.baseline), "protocol": digest(args.protocol)}}
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
