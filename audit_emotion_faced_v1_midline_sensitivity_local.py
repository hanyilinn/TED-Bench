#!/usr/bin/env python3
"""Independent local score/coverage audit of frozen midline sensitivity results."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from audit_emotion_faced_deap_transfer_v1_pilot_local import close, f1_binary


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "emotion_faced_v1_midline_inference_sensitivity_plan_20260927.json"
OUTPUT = ROOT / "paper_outputs" / "emotion_faced_v1_midline_sensitivity_20260927"
OLDER = ROOT / "paper_outputs" / "emotion_faced_v1_development_diagnosis_20260926" / \
    "corrected_transfer_dev_20260927" / "summary.json"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
SUBJECTS = ("sub-000", "sub-001", "sub-041")
CONDITIONS = ("original", "rereference_only", "synthetic_midline")


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    old = json.loads(OLDER.read_text(encoding="utf-8"))
    summary = json.loads((OUTPUT / "summary.json").read_text(encoding="utf-8"))
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    assert summary["plan_id"] == plan["id"]
    assert summary["plan_sha256"] == plan_sha
    assert summary["subjects"] == list(SUBJECTS)
    assert summary["independent_confirmation"] is False
    checks = 4
    for family in FAMILIES:
        rows = []
        for sid in SUBJECTS:
            row = json.loads((OUTPUT / family / sid / "summary.json")
                             .read_text(encoding="utf-8"))
            assert row["status"] == "complete"
            assert row["plan_sha256"] == plan_sha
            assert row["family"] == family and row["subject"] == sid
            assert row["baseline_parity"] is True
            assert row["confirmation_access"] is False
            reference = old["families"][family]["subject_rows"][sid]
            assert row["target_cache_sha256"] == reference["target_cache_sha256"]
            labels = row["labels"]
            original = row["predictions"]["original"]
            assert len(labels) == len(original) == 28
            close(f1_binary(labels, original), reference["scratch_macro_f1"])
            covered = []
            assert len(row["folds"]) == 4
            for fold in row["folds"]:
                test = fold["test_idx"]
                assert len(test) == 7
                assert [labels[i] for i in test] == fold["test_labels"]
                for condition in CONDITIONS:
                    assert [row["predictions"][condition][i] for i in test] == \
                           fold["condition_predictions"][condition]
                    checks += 1
                covered.extend(test)
                checks += 2
            assert sorted(covered) == list(range(28))
            for condition in CONDITIONS:
                pred = row["predictions"][condition]
                assert len(pred) == 28 and set(pred) <= {0, 1}
                score = row["scores"][condition]
                close(f1_binary(labels, pred), score["macro_f1"])
                assert sum(pred) == score["predicted_positive"]
                assert sum(a != b for a, b in zip(pred, original)) == \
                       score["switches_vs_original"]
                checks += 4
            rows.append(row)
            checks += 12
        for condition in CONDITIONS:
            aggregate = summary["families"][family][condition]
            mean = sum(r["scores"][condition]["macro_f1"] for r in rows) / 3
            switches = sum(r["scores"][condition]["switches_vs_original"]
                           for r in rows)
            close(mean, aggregate["mean_subject_macro_f1"])
            assert switches == aggregate["total_prediction_switches_vs_original"]
            checks += 2
    report = (f"# Midline inference sensitivity local audit\n\n"
              f"PASS: {checks} archived-cache, fold-coverage, score, switch and "
              f"aggregate checks.\n\n"
              "This verifies saved predictions and old-score parity, not the GPU inference "
              "operations or a causal training-channel effect.\n")
    (OUTPUT / "LOCAL_AUDIT.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
