#!/usr/bin/env python3
"""Matched pilot screen for FACED DeepConvNet hybrid waveform loss."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PILOT = ("sub-000", "sub-001", "sub-041")
FAMILIES = ("V_DC", "A_DC")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--fixed-summary", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    fixed = json.loads(args.fixed_summary.read_text(encoding="utf-8"))
    families = {}
    for family in FAMILIES:
        matched = fixed["arms"]["clean"]["families"][family]["subject_rows"]
        rows = {}
        for sid in PILOT:
            row = json.loads((args.model_root / family / sid / "summary.json").read_text(encoding="utf-8"))
            if (row["status"] != "complete" or row["family"] != family or
                    row["subject"] != sid or len(row["predictions"]) != 28 or
                    row["class_counts"] != matched[sid]["class_counts"] or
                    any(fold["hyperparameters"]["loss_mode"] != "hybrid_equal"
                        for fold in row["folds"])):
                raise RuntimeError(f"invalid or incomplete hybrid result {family}/{sid}")
            rows[sid] = {
                "hybrid_macro_f1": row["macro_f1"],
                "matched_fixed_epoch_macro_f1": matched[sid]["macro_f1"],
                "paired_delta": row["macro_f1"] - matched[sid]["macro_f1"],
                "predicted_positive": int(sum(row["predictions"])),
                "label_positive": row["class_counts"][1],
            }
        hybrid = float(np.mean([x["hybrid_macro_f1"] for x in rows.values()]))
        baseline = float(np.mean([x["matched_fixed_epoch_macro_f1"] for x in rows.values()]))
        families[family] = {
            "mean_hybrid_macro_f1": hybrid,
            "mean_matched_fixed_epoch_macro_f1": baseline,
            "mean_paired_delta": hybrid - baseline,
            "positive_subjects": sum(x["paired_delta"] > 0 for x in rows.values()),
            "pilot_advance_family": hybrid >= 0.55 and hybrid - baseline >= 0.03,
            "subject_rows": rows,
        }
    advance = all(row["pilot_advance_family"] for row in families.values())
    payload = {
        "amendment_id": "emotion_faced_v1_dc_hybrid_loss_pilot_20260926",
        "stage": "FACED development pilot only", "confirmation_access": False,
        "families": families, "pilot_advance_to_full_development": advance,
        "note": "This two-family DeepConvNet screen cannot establish the original four-family task gate.",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED DeepConvNet hybrid-loss development pilot", "",
             "Same waveform architecture and trial folds; class-weighted segment/trial loss mixed equally. "
             "This is not independent confirmation.", "",
             "| Family | Matched fixed-epoch macro-F1 | Hybrid macro-F1 | Paired delta | Positive subjects | Family advance? |",
             "|---|---:|---:|---:|---:|:---:|"]
    for family, row in families.items():
        lines.append(f"| {family} | {row['mean_matched_fixed_epoch_macro_f1']:.4f} | "
                     f"{row['mean_hybrid_macro_f1']:.4f} | {row['mean_paired_delta']:+.4f} | "
                     f"{row['positive_subjects']}/3 | "
                     f"{'yes' if row['pilot_advance_family'] else 'no'} |")
    lines.extend(["", f"Both DeepConvNet families advance: {'YES' if advance else 'NO'}.", ""])
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
