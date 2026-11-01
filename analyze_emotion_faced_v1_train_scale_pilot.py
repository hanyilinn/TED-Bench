#!/usr/bin/env python3
"""Matched three-subject four-family FACED train-fold scale pilot decision."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PILOT = ("sub-000", "sub-001", "sub-041")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-root", type=Path, required=True)
    p.add_argument("--baseline-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for family in FAMILIES:
        scores, baseline = [], []
        for sid in PILOT:
            current = json.loads((args.pilot_root / family / sid / "summary.json")
                                 .read_text(encoding="utf-8"))
            old = json.loads((args.baseline_root / "clean" / family / sid / "summary.json")
                             .read_text(encoding="utf-8"))
            if current["status"] != "complete" or old["status"] != "complete":
                raise RuntimeError("incomplete pilot or baseline")
            if current["labels"] != old["labels"]:
                raise RuntimeError("pilot/baseline label mismatch")
            for a, b in zip(current["folds"], old["folds"]):
                if a["train_idx"] != b["train_idx"] or a["test_idx"] != b["test_idx"]:
                    raise RuntimeError("pilot/baseline outer-fold mismatch")
            scores.append(float(current["macro_f1"]))
            baseline.append(float(old["macro_f1"]))
        rows.append({"family": family, "subjects": list(PILOT),
                     "scaled_subject_macro_f1": scores,
                     "baseline_subject_macro_f1": baseline,
                     "scaled_mean_macro_f1": float(np.mean(scores)),
                     "baseline_mean_macro_f1": float(np.mean(baseline)),
                     "paired_mean_gain": float(np.mean(np.asarray(scores) - baseline))})
    viable = sum(row["scaled_mean_macro_f1"] >= 0.55 for row in rows)
    improved = sum(row["paired_mean_gain"] > 0 for row in rows)
    advance = viable >= 3 and improved >= 3
    result = {"amendment_id": "emotion_faced_v1_train_scale_pilot_20260926",
              "stage": "three-subject development clean-only train-fold scalar normalization",
              "subjects": list(PILOT), "families": rows,
              "n_viable_families": viable, "n_improved_families": improved,
              "advance_screen_pass": advance, "confirmation_access": False,
              "interpretation": "Pilot only; no denoising or independent-validation claim."}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED train-fold scale waveform pilot", "",
             "Three original development pilot subjects; identical whole-video outer folds "
             "and fixed-epoch networks; scaler estimated from outer training trials only.", "",
             "| Family | Per-segment z-score baseline | Train-fold RMS scale | Paired gain |",
             "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['family']} | {row['baseline_mean_macro_f1']:.4f} | "
                     f"{row['scaled_mean_macro_f1']:.4f} | {row['paired_mean_gain']:+.4f} |")
    lines.extend(["", f"Pilot advance screen: {'PASS' if advance else 'FAIL'} "
                  f"({viable}/4 viable, {improved}/4 improved).", "",
                  "This cannot establish an external-validation or denoising conclusion.", ""])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
