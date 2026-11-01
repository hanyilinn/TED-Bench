#!/usr/bin/env python3
"""Paired, development-only screen for stimulus-disjoint FACED transfer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PILOT = ("sub-000", "sub-001", "sub-041")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--fixed-summary", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    baseline = json.loads(args.fixed_summary.read_text(encoding="utf-8"))
    families = {}
    all_deltas = []
    for family in FAMILIES:
        rows = {}
        baseline_rows = baseline["arms"]["clean"]["families"][family]["subject_rows"]
        for sid in PILOT:
            row = json.loads((args.model_root / family / sid / "summary.json").read_text(encoding="utf-8"))
            if row["status"] != "complete" or row["subject"] != sid or row["family"] != family:
                raise RuntimeError(f"invalid or incomplete transfer result {family}/{sid}")
            if (len(row["labels"]) != 28 or len(row["predictions"]) != 28 or
                    row["class_counts"] != baseline_rows[sid]["class_counts"]):
                raise RuntimeError(f"label count or prediction geometry mismatch {family}/{sid}")
            for fold in row["folds"]:
                if fold["pretraining_video_overlap_with_test"]:
                    raise RuntimeError(f"stimulus leakage detected {family}/{sid}")
                if sid in fold["pretraining_subjects"] or fold["pretraining_subject_count"] != 19:
                    raise RuntimeError(f"subject leakage detected {family}/{sid}")
            ref = baseline_rows[sid]["macro_f1"]
            rows[sid] = {
                "transfer_macro_f1": row["macro_f1"],
                "matched_fixed_epoch_macro_f1": ref,
                "paired_delta": row["macro_f1"] - ref,
            }
            all_deltas.append(row["macro_f1"] - ref)
        transfer = float(np.mean([x["transfer_macro_f1"] for x in rows.values()]))
        matched = float(np.mean([x["matched_fixed_epoch_macro_f1"] for x in rows.values()]))
        families[family] = {
            "n_pilot_subjects": 3,
            "mean_transfer_macro_f1": transfer,
            "mean_matched_fixed_epoch_macro_f1": matched,
            "mean_paired_delta": transfer - matched,
            "positive_subjects": sum(x["paired_delta"] > 0 for x in rows.values()),
            "subject_rows": rows,
        }
    positive_families = sum(row["mean_paired_delta"] > 0 for row in families.values())
    pooled_delta = float(np.mean(all_deltas))
    advance = pooled_delta >= 0.03 and positive_families >= 3
    payload = {
        "stage": "FACED development pilot only",
        "amendment_id": "emotion_faced_v1_stimulus_disjoint_transfer_pilot_20260926",
        "confirmation_access": False,
        "families": families,
        "pooled_mean_paired_delta": pooled_delta,
        "positive_families": positive_families,
        "pilot_advance_to_full_development": advance,
        "note": "Three development subjects are not independent confirmation and cannot satisfy the original 0.55 clean-task gate.",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED stimulus-disjoint transfer development pilot", "",
             "Pretraining excluded both the target subject and every held-out video identity. "
             "This is a three-subject development diagnostic, not independent confirmation.", "",
             "| Family | Fixed-epoch matched macro-F1 | Transfer macro-F1 | Paired delta | Positive subjects |",
             "|---|---:|---:|---:|---:|"]
    for family, row in families.items():
        lines.append(f"| {family} | {row['mean_matched_fixed_epoch_macro_f1']:.4f} | "
                     f"{row['mean_transfer_macro_f1']:.4f} | "
                     f"{row['mean_paired_delta']:+.4f} | {row['positive_subjects']}/3 |")
    lines.extend(["", f"Pooled paired delta: {pooled_delta:+.4f}; "
                  f"positive families: {positive_families}/4; "
                  f"pilot advance screen: {'PASS' if advance else 'FAIL'}.", ""])
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
