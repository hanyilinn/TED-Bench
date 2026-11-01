#!/usr/bin/env python3
"""Independent local fold, metric, gate and source-audit check for native30 pilot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from audit_emotion_faced_deap_transfer_v1_pilot_local import close, f1_binary


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "emotion_faced_deap_transfer_v2_native30_pilot_plan_20260927.json"
OUT = ROOT / "paper_outputs"
DETAIL = OUT / "emotion_faced_deap_transfer_v2_native30_pilot_20260927"
SUMMARY = OUT / "emotion_faced_deap_transfer_v2_native30_summary_20260927.json"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
SUBJECTS = ("sub-000", "sub-001", "sub-041")


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    result = json.loads(SUMMARY.read_text(encoding="utf-8"))
    plan_sha = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    assert result["amendment_id"] == plan["amendment_id"]
    assert result["plan_sha256"] == plan_sha
    assert result["pilot_subjects"] == list(SUBJECTS)
    assert result["independent_confirmation"] is False
    assert (DETAIL / "source_audit_before.json").read_bytes() == \
           (DETAIL / "source_audit_after.json").read_bytes()
    checks = 5
    passed = 0
    for family in FAMILIES:
        rows, source_hashes = [], set()
        for sid in SUBJECTS:
            row = json.loads((DETAIL / family / sid / "summary.json").read_text(
                encoding="utf-8"))
            assert row["status"] == "complete"
            assert row["family"] == family and row["subject"] == sid
            assert row["plan_sha256"] == plan_sha
            assert row["confirmation_access"] is False
            assert len(row["target_channels"]) == 30
            labels = row["labels"]
            transfer = row["transfer_predictions"]
            scratch = row["scratch_predictions"]
            assert len(labels) == len(transfer) == len(scratch) == 28
            assert set(labels) == {0, 1}
            assert set(transfer) <= {0, 1} and set(scratch) <= {0, 1}
            indices = []
            assert len(row["folds"]) == 4
            for fold in row["folds"]:
                train = fold["target_train_idx"]
                test = fold["target_test_idx"]
                assert len(train) == 21 and len(test) == 7
                assert set(train).isdisjoint(test)
                assert set(train) | set(test) == set(range(28))
                assert [labels[i] for i in test] == fold["test_labels"]
                assert [transfer[i] for i in test] == fold["transfer_test_predictions"]
                assert [scratch[i] for i in test] == fold["scratch_test_predictions"]
                indices.extend(test)
                checks += 6
            assert sorted(indices) == list(range(28))
            close(f1_binary(labels, transfer), row["transfer_macro_f1"])
            close(f1_binary(labels, scratch), row["scratch_macro_f1"])
            source_hashes.add(row["source_checkpoint_sha256"])
            rows.append(row)
            checks += 14
        assert len(source_hashes) == 1
        t = sum(r["transfer_macro_f1"] for r in rows) / 3
        s = sum(r["scratch_macro_f1"] for r in rows) / 3
        pos = sum(r["transfer_macro_f1"] - r["scratch_macro_f1"] > 1e-12
                  for r in rows)
        f = result["families"][family]
        close(t, f["mean_transfer_macro_f1"])
        close(s, f["mean_scratch_macro_f1"])
        close(t - s, f["mean_paired_delta"])
        assert pos == f["positive_subjects"]
        gate = t >= .55 and t - s >= .03 and pos >= 2
        assert gate == f["pilot_progression_pass"]
        passed += gate
        checks += 7
    assert passed == result["passed_families"]
    assert (passed >= 3) == result["advance_to_full_development"]
    checks += 2
    report = (f"# Native-30 transfer pilot independent local audit\n\n"
              f"PASS: {checks} allocation, fold, metric, gate and source-structural "
              f"checks.\n\nPassed families: {passed}/4. Full-development advance: "
              f"{'YES' if passed >= 3 else 'NO'}.\n\n"
              "This audit does not rerun model training or hash every source EEG byte.\n")
    (DETAIL / "LOCAL_AUDIT.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
