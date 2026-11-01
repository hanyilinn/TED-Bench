#!/usr/bin/env python3
"""Post-hoc descriptive prediction diagnosis of archived 26-channel transfer pilot."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DETAIL = ROOT / "paper_outputs" / "emotion_faced_deap_transfer_v1_pilot_20260927"
OLD = ROOT / "paper_outputs" / "emotion_faced_v1_development_diagnosis_20260926" / \
    "corrected_transfer_dev_20260927" / "summary.json"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
PILOT = ("sub-000", "sub-001", "sub-041")


def main():
    older = json.loads(OLD.read_text(encoding="utf-8"))
    assert older["confirmation_access"] is False
    rows = []
    for family in FAMILIES:
        for sid in PILOT:
            current = json.loads((DETAIL / family / sid / "summary.json").read_text(
                encoding="utf-8"))
            prior = older["families"][family]["subject_rows"][sid]
            assert current["target_cache_sha256"] == prior["target_cache_sha256"]
            y = current["labels"]
            trans = current["transfer_predictions"]
            scratch = current["scratch_predictions"]
            assert len(y) == len(trans) == len(scratch) == 28
            rows.append({
                "family": family, "subject": sid,
                "positive_labels": sum(y),
                "positive_transfer_26": sum(trans),
                "positive_scratch_26": sum(scratch),
                "single_class_transfer_26": sum(trans) in (0, 28),
                "single_class_scratch_26": sum(scratch) in (0, 28),
                "transfer_26_macro_f1": current["transfer_macro_f1"],
                "scratch_26_macro_f1": current["scratch_macro_f1"],
                "scratch_30_macro_f1_prior": prior["scratch_macro_f1"],
                "paired_transfer_minus_scratch_26":
                    current["transfer_macro_f1"] - current["scratch_macro_f1"],
                "scratch_26_minus_prior_30":
                    current["scratch_macro_f1"] - prior["scratch_macro_f1"],
            })
    by_family = {}
    for family in FAMILIES:
        sub = [r for r in rows if r["family"] == family]
        by_family[family] = {
            "single_class_transfer_26": sum(r["single_class_transfer_26"] for r in sub),
            "single_class_scratch_26": sum(r["single_class_scratch_26"] for r in sub),
            "mean_scratch_26_minus_prior_30":
                sum(r["scratch_26_minus_prior_30"] for r in sub) / 3,
            "mean_transfer_minus_scratch_26":
                sum(r["paired_transfer_minus_scratch_26"] for r in sub) / 3,
            "subject_deltas": {r["subject"]: r["paired_transfer_minus_scratch_26"]
                               for r in sub},
        }
    payload = {"status": "post_hoc_descriptive_not_confirmatory",
               "n_pilot_subjects": 3, "n_families": 4,
               "families": by_family, "rows": rows,
               "comparability_caveat": "26-channel and earlier 30-channel scratch runs share source cache SHA and target folds, but differ in channel set/rereference and initialization seeds; differences cannot be assigned causally to montage alone.",
               "confirmation_access": False}
    (DETAIL / "PREDICTION_DIAGNOSTIC.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# DEAP→FACED pilot prediction diagnosis (post hoc)", "",
             "This uses only archived predictions and the prior 30-channel corrected-transfer summary; no new EEG, labels, or models were accessed.",
             "The independent unit for any population inference remains the participant, not 28 videos or 224 segments.", "",
             "| Family | 26ch single-class transfer/scratch | Mean 26ch scratch − earlier 30ch scratch | Transfer − scratch 26ch by subject (000,001,041) |",
             "|---|---:|---:|---:|"]
    for family in FAMILIES:
        f = by_family[family]
        d = f["subject_deltas"]
        lines.append(f"| {family} | {f['single_class_transfer_26']}/3 / "
                     f"{f['single_class_scratch_26']}/3 | "
                     f"{f['mean_scratch_26_minus_prior_30']:+.4f} | "
                     f"{d['sub-000']:+.4f}, {d['sub-001']:+.4f}, "
                     f"{d['sub-041']:+.4f} |")
    lines += ["", "## Evidence boundary", "",
              "The three-person gains are heterogeneous. A large average gain in one family must not be interpreted as a reproducible transfer effect or as denoising recovery.",
              "The 26ch versus earlier 30ch scratch contrast holds the target-cache bytes fixed, but changes channels/reference and initialization; it is a diagnostic association, not a montage effect estimate.",
              "The pilot's fixed progression failed 0/4; no full-development or confirmation access follows from this analysis.", "",
              "Procedure reference: Kassis et al., *Scientific Agent Skills*, arXiv:2609.00065 (current v2 checked 2026-09-27); used to separate observed outputs from causal hypotheses, not to validate the result.", ""]
    (DETAIL / "PREDICTION_DIAGNOSTIC.md").write_text("\n".join(lines),
                                                      encoding="utf-8")
    print("Prediction diagnostic written; see UTF-8 report file.")


if __name__ == "__main__":
    main()
