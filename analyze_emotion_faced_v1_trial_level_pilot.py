#!/usr/bin/env python3
"""Matched development-only screen of FACED trial-level waveform training."""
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
        matched = baseline["arms"]["clean"]["families"][family]["subject_rows"]
        subject_rows = {}
        for sid in PILOT:
            row = json.loads((args.model_root / family / sid / "summary.json").read_text(encoding="utf-8"))
            if (row["status"] != "complete" or row["subject"] != sid or
                    row["family"] != family or len(row["predictions"]) != 28 or
                    row["class_counts"] != matched[sid]["class_counts"]):
                raise RuntimeError(f"invalid or incomplete trial-level result {family}/{sid}")
            delta = row["macro_f1"] - matched[sid]["macro_f1"]
            subject_rows[sid] = {
                "trial_level_macro_f1": row["macro_f1"],
                "matched_fixed_epoch_macro_f1": matched[sid]["macro_f1"],
                "paired_delta": delta,
            }
            all_deltas.append(delta)
        trial_mean = float(np.mean([x["trial_level_macro_f1"] for x in subject_rows.values()]))
        matched_mean = float(np.mean([x["matched_fixed_epoch_macro_f1"] for x in subject_rows.values()]))
        families[family] = {
            "n_pilot_subjects": 3,
            "mean_trial_level_macro_f1": trial_mean,
            "mean_matched_fixed_epoch_macro_f1": matched_mean,
            "mean_paired_delta": trial_mean - matched_mean,
            "positive_subjects": sum(x["paired_delta"] > 0 for x in subject_rows.values()),
            "subject_rows": subject_rows,
        }
    pooled_delta = float(np.mean(all_deltas))
    positive_families = sum(row["mean_paired_delta"] > 0 for row in families.values())
    advance = pooled_delta >= 0.03 and positive_families >= 3
    payload = {
        "amendment_id": "emotion_faced_v1_trial_level_waveform_loss_pilot_20260926",
        "stage": "FACED development pilot only", "confirmation_access": False,
        "families": families, "pooled_mean_paired_delta": pooled_delta,
        "positive_families": positive_families,
        "pilot_advance_to_full_development": advance,
        "note": "Pilot cannot satisfy the original >=0.55 clean-task gate or confirm denoising recovery.",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED trial-level waveform-loss development pilot", "",
             "Same trial folds and TSception/DeepConvNet architectures as the clean fixed-epoch baseline. "
             "Only the training objective changes to aggregate eight segment logits before loss. "
             "This is not independent confirmation.", "",
             "| Family | Fixed-epoch matched macro-F1 | Trial-loss macro-F1 | Paired delta | Positive subjects |",
             "|---|---:|---:|---:|---:|"]
    for family, row in families.items():
        lines.append(f"| {family} | {row['mean_matched_fixed_epoch_macro_f1']:.4f} | "
                     f"{row['mean_trial_level_macro_f1']:.4f} | "
                     f"{row['mean_paired_delta']:+.4f} | {row['positive_subjects']}/3 |")
    lines.extend(["", f"Pooled paired delta: {pooled_delta:+.4f}; "
                  f"positive families: {positive_families}/4; "
                  f"pilot advance screen: {'PASS' if advance else 'FAIL'}.", ""])
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
