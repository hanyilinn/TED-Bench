#!/usr/bin/env python3
"""Frozen three-subject FACED 0.5-47-Hz clean-decoder development screen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


AMENDMENT = "emotion_faced_v1_lowcut_pilot_20260926"
SUBJECTS = ("sub-000", "sub-001", "sub-041")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--corrected-screen", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    quality = {}
    for sid in SUBJECTS:
        row = json.loads((args.cache_root / f"{sid}.json").read_text(encoding="utf-8"))
        if (row.get("amendment_id") != AMENDMENT or row.get("status") != "complete"
                or row.get("edge_quality_gate_pass") is not True
                or row.get("same_labels_ratings_video_order_and_source_samples") is not True):
            raise RuntimeError(f"low-cut quality or identity gate failed: {sid}")
        quality[sid] = row["quality"]
    corrected = json.loads(args.corrected_screen.read_text(encoding="utf-8"))
    if corrected.get("confirmation_access") is not False:
        raise RuntimeError("unexpected corrected-screen provenance")
    results = {}
    for family in FAMILIES:
        control = {x["subject"]: x for x in corrected["families"][family]["completed_subjects"]}
        rows = {}
        for sid in SUBJECTS:
            path = args.model_root / "clean" / family / sid / "summary.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            if (row.get("status") != "complete" or row.get("arm") != "clean"
                    or row.get("family") != family or row.get("subject") != sid
                    or row.get("class_counts") != control[sid]["class_counts"]
                    or len(row.get("labels", [])) != 28
                    or len(row.get("predictions", [])) != 28
                    or len(row.get("folds", [])) != 4):
                raise RuntimeError(f"low-cut decoder audit failed: {path}")
            rows[sid] = {"macro_f1": row["macro_f1"],
                         "corrected_1_45_macro_f1": control[sid]["corrected_macro_f1"],
                         "class_counts": row["class_counts"]}
        trial = np.asarray([rows[s]["macro_f1"] for s in SUBJECTS], dtype=float)
        baseline = np.asarray([rows[s]["corrected_1_45_macro_f1"] for s in SUBJECTS], dtype=float)
        mean = float(trial.mean())
        delta = float((trial - baseline).mean())
        results[family] = {
            "subjects": rows,
            "n_subjects": 3,
            "mean_lowcut_macro_f1": mean,
            "mean_corrected_1_45_macro_f1": float(baseline.mean()),
            "paired_mean_difference": delta,
            "pilot_advance_pass": mean >= 0.55 and delta > 0,
        }
    passing = [f for f, row in results.items() if row["pilot_advance_pass"]]
    payload = {
        "amendment_id": AMENDMENT,
        "stage": "FACED development three-subject low-cut clean decoder pilot",
        "subjects": list(SUBJECTS),
        "quality": quality,
        "families": results,
        "passing_families": passing,
        "n_passing_families": len(passing),
        "advance_to_full_development": len(passing) >= 3,
        "confirmation_access": False,
        "note": "All three subjects were previously probed. This is not independent confirmation.",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# FACED 0.5–47 Hz clean-waveform development pilot", "",
        "The technical quality gate passed for all three previously probed development participants. No confirmation EEG or ratings were opened.", "",
        "| Family | N | 0.5–47 Hz macro-F1 | Matched corrected 1–45 Hz | Paired difference | Pilot pass |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for family, row in results.items():
        lines.append(f"| {family} | 3 | {row['mean_lowcut_macro_f1']:.4f} | "
                     f"{row['mean_corrected_1_45_macro_f1']:.4f} | "
                     f"{row['paired_mean_difference']:+.4f} | "
                     f"{'YES' if row['pilot_advance_pass'] else 'NO'} |")
    lines.extend(["", f"Advance to all 20 development participants: {'YES' if len(passing) >= 3 else 'NO'} "
                  f"({len(passing)}/4 families).", "No denoising grid or FACED confirmation was opened.", ""])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
