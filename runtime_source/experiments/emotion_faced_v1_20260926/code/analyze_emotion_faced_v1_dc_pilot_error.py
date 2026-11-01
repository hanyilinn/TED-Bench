#!/usr/bin/env python3
"""Describe, without model selection, DeepConvNet pilot prediction and loss behavior."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PILOT = ("sub-000", "sub-001", "sub-041")
FAMILIES = ("V_DC", "A_DC")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trial-root", type=Path, required=True)
    p.add_argument("--fixed-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    results = {}
    for family in FAMILIES:
        rows = {}
        for sid in PILOT:
            trial = json.loads((args.trial_root / family / sid / "summary.json").read_text(encoding="utf-8"))
            fixed = json.loads((args.fixed_root / "clean" / family / sid / "summary.json").read_text(encoding="utf-8"))
            if (trial["status"] != "complete" or fixed["status"] != "complete" or
                    trial["labels"] != fixed["labels"] or trial["class_counts"] != fixed["class_counts"]):
                raise RuntimeError(f"mismatched matched-subject results {family}/{sid}")
            loss_start = [fold["train_losses"][0] for fold in trial["folds"]]
            loss_end = [fold["train_losses"][-1] for fold in trial["folds"]]
            rows[sid] = {
                "class_counts": trial["class_counts"],
                "trial_macro_f1": trial["macro_f1"],
                "fixed_macro_f1": fixed["macro_f1"],
                "trial_predicted_positive": int(sum(trial["predictions"])),
                "fixed_predicted_positive": int(sum(fixed["predictions"])),
                "trial_train_loss_first_mean": float(np.mean(loss_start)),
                "trial_train_loss_last_mean": float(np.mean(loss_end)),
            }
        results[family] = rows
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED DeepConvNet three-subject pilot error description", "",
             "This development-only readout diagnoses predictions and training loss. "
             "It does not establish why performance changed.", "",
             "| Family | Subject | Labels positive | Trial-loss predicted positive | Fixed predicted positive | Trial-loss F1 | Fixed F1 | Trial-loss training CE first→last |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for family, family_rows in results.items():
        for sid, row in family_rows.items():
            lines.append(f"| {family} | {sid} | {row['class_counts'][1]}/28 | "
                         f"{row['trial_predicted_positive']}/28 | "
                         f"{row['fixed_predicted_positive']}/28 | "
                         f"{row['trial_macro_f1']:.4f} | {row['fixed_macro_f1']:.4f} | "
                         f"{row['trial_train_loss_first_mean']:.3f}→"
                         f"{row['trial_train_loss_last_mean']:.3f} |")
    lines.append("")
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
