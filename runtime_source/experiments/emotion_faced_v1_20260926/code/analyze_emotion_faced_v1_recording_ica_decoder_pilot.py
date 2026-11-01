#!/usr/bin/env python3
"""Frozen three-subject, four-family recording-ICA pilot advance decision."""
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
            cur = json.loads((args.pilot_root / family / sid / "summary.json")
                             .read_text(encoding="utf-8"))
            old = json.loads((args.baseline_root / "clean" / family / sid / "summary.json")
                             .read_text(encoding="utf-8"))
            if cur["status"] != "complete" or old["status"] != "complete":
                raise RuntimeError("incomplete pilot or matched baseline")
            if cur["labels"] != old["labels"]:
                raise RuntimeError("ICA/baseline label mismatch")
            for c, b in zip(cur["folds"], old["folds"]):
                if c["train_idx"] != b["train_idx"] or c["test_idx"] != b["test_idx"]:
                    raise RuntimeError("ICA/baseline fold mismatch")
            scores.append(float(cur["macro_f1"]))
            baseline.append(float(old["macro_f1"]))
        rows.append({"family": family, "subjects": list(PILOT),
                     "ica_subject_macro_f1": scores,
                     "baseline_subject_macro_f1": baseline,
                     "ica_mean_macro_f1": float(np.mean(scores)),
                     "baseline_mean_macro_f1": float(np.mean(baseline)),
                     "paired_mean_gain": float(np.mean(np.asarray(scores) - baseline))})
    n_viable = sum(x["ica_mean_macro_f1"] >= 0.55 for x in rows)
    n_improved = sum(x["paired_mean_gain"] > 0 for x in rows)
    advance = n_viable >= 3 and n_improved >= 3
    payload = {"amendment_id": "emotion_faced_v1_recording_ica_decoder_pilot_20260926",
               "stage": "three-subject development clean-only ICA pilot",
               "subjects": list(PILOT), "families": rows,
               "n_viable_families": n_viable, "n_improved_families": n_improved,
               "advance_screen_pass": advance,
               "confirmation_access": False,
               "interpretation": "Pilot screen only; no FACED confirmation or denoising-grid claim."}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED recording-level ICA waveform decoder pilot", "",
             "Three original eligible development subjects; whole-video trial-disjoint folds; "
             "ICA fitted on each outer training fold only.", "",
             "| Family | Late32 baseline | Recording-ICA clean | Paired gain |",
             "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['family']} | {row['baseline_mean_macro_f1']:.4f} | "
                     f"{row['ica_mean_macro_f1']:.4f} | {row['paired_mean_gain']:+.4f} |")
    lines.extend(["", f"Pilot advance screen: {'PASS' if advance else 'FAIL'} "
                  f"({n_viable}/4 viable, {n_improved}/4 improved).", "",
                  "This is not independent validation or a denoising result.", ""])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
