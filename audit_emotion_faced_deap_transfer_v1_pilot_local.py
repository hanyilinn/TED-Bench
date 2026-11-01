#!/usr/bin/env python3
"""Independent local arithmetic and held-out-video audit of transfer pilot JSON."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "emotion_faced_deap_transfer_v1_pilot_plan_20260927.json"
OUTPUT = ROOT / "paper_outputs"
DETAIL = OUTPUT / "emotion_faced_deap_transfer_v1_pilot_20260927"
SUMMARY = OUTPUT / "emotion_faced_deap_transfer_v1_pilot_summary_20260927.json"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
PILOT = ("sub-000", "sub-001", "sub-041")


def f1_binary(y, pred):
    result = []
    for cls in (0, 1):
        tp = sum(a == cls and b == cls for a, b in zip(y, pred))
        fp = sum(a != cls and b == cls for a, b in zip(y, pred))
        fn = sum(a == cls and b != cls for a, b in zip(y, pred))
        denom = 2 * tp + fp + fn
        result.append(0.0 if denom == 0 else 2 * tp / denom)
    return sum(result) / 2


def close(a, b):
    assert abs(a - b) < 1e-12, (a, b)


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    plan_hash = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    assert plan["target_dataset"]["pilot_subjects"] == list(PILOT)
    assert plan["families"] == list(FAMILIES)
    assert summary["plan_sha256"] == plan_hash
    assert summary["pilot_subjects"] == list(PILOT)
    assert summary["independent_confirmation"] is False
    assert DETAIL.joinpath("source_audit_before.json").read_bytes() == \
           DETAIL.joinpath("source_audit_after.json").read_bytes()
    n_checks = 6
    passed = 0
    for family in FAMILIES:
        rows = []
        source_hashes = set()
        for sid in PILOT:
            row = json.loads((DETAIL / family / sid / "summary.json").read_text(
                encoding="utf-8"))
            assert row["amendment_id"] == plan["amendment_id"]
            assert row["plan_sha256"] == plan_hash
            assert row["subject"] == sid and row["family"] == family
            assert row["status"] == "complete" and row["confirmation_access"] is False
            assert len(row["common_channels"]) == 26
            labels = row["labels"]
            transfer = row["transfer_predictions"]
            scratch = row["scratch_predictions"]
            assert len(labels) == len(transfer) == len(scratch) == 28
            assert set(labels) == {0, 1}
            assert set(transfer) <= {0, 1} and set(scratch) <= {0, 1}
            seen = []
            assert len(row["folds"]) == 4
            for fold in row["folds"]:
                train = fold["target_train_idx"]
                test = fold["target_test_idx"]
                assert set(train).isdisjoint(test)
                assert set(train) | set(test) == set(range(28))
                assert len(train) == 21 and len(test) == 7
                assert [labels[i] for i in test] == fold["test_labels"]
                assert [transfer[i] for i in test] == fold["transfer_test_predictions"]
                assert [scratch[i] for i in test] == fold["scratch_test_predictions"]
                seen.extend(test)
                n_checks += 7
            assert sorted(seen) == list(range(28))
            close(f1_binary(labels, transfer), row["transfer_macro_f1"])
            close(f1_binary(labels, scratch), row["scratch_macro_f1"])
            source_hashes.add(row["source_checkpoint_sha256"])
            rows.append(row)
            n_checks += 14
        assert len(source_hashes) == 1
        mean_transfer = sum(r["transfer_macro_f1"] for r in rows) / 3
        mean_scratch = sum(r["scratch_macro_f1"] for r in rows) / 3
        positive = sum(r["transfer_macro_f1"] > r["scratch_macro_f1"] + 1e-12
                       for r in rows)
        s = summary["families"][family]
        close(s["mean_transfer_macro_f1"], mean_transfer)
        close(s["mean_scratch_macro_f1"], mean_scratch)
        close(s["mean_paired_delta"], mean_transfer - mean_scratch)
        assert s["positive_subjects"] == positive
        expected_pass = mean_transfer >= .55 and mean_transfer - mean_scratch >= .03 \
            and positive >= 2
        assert s["pilot_progression_pass"] == expected_pass
        passed += expected_pass
        n_checks += 7
    assert summary["passed_families"] == passed
    assert summary["advance_to_full_development"] == (passed >= 3)
    n_checks += 2
    report = (f"# Independent local transfer-pilot audit\n\n"
              f"PASS: {n_checks} allocation, fold-coverage, arithmetic, gate and "
              f"source-audit checks.\n\n"
              f"Passed families: {passed}/4. Full-development progression: "
              f"{'YES' if passed >= 3 else 'NO'}.\n\n"
              "This audit uses archived output JSON and the source structural audit; "
              "it does not independently rerun model training or hash every source EEG sample.\n")
    (DETAIL / "LOCAL_AUDIT.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
