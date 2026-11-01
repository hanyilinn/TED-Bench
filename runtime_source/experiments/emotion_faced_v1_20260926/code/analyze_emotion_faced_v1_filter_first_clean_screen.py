#!/usr/bin/env python3
"""All-development FACED corrected clean carrier screen; old cache is QC-only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
ENDPOINT = {"V_TS": "V", "A_TS": "A", "V_DC": "V", "A_DC": "A"}
DECODER = {"V_TS": "TSception", "A_TS": "TSception",
           "V_DC": "DeepConvNet", "A_DC": "DeepConvNet"}
AMENDMENT = "emotion_faced_v1_filter_first_clean_screen_20260926"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--quality-summary", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--old-model-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    subjects = json.loads(args.allocation.read_text(encoding="utf-8"))["development_subjects"]
    quality = json.loads(args.quality_summary.read_text(encoding="utf-8"))
    if (len(subjects) != 20 or quality.get("subjects") != subjects or
            not quality.get("all_quality_gates_pass")):
        raise RuntimeError("corrected 20-subject signal-quality gate absent")
    families = {}
    for family in FAMILIES:
        completed = []
        ineligible = []
        for sid in subjects:
            new = json.loads((args.model_root / "clean" / family / sid / "summary.json")
                             .read_text(encoding="utf-8"))
            old = json.loads((args.old_model_root / "clean" / family / sid / "summary.json")
                             .read_text(encoding="utf-8"))
            if new["status"] != old["status"]:
                raise RuntimeError(f"eligibility changed for {family}/{sid}")
            if new["status"] == "ineligible":
                if new["class_counts"] != old["class_counts"]:
                    raise RuntimeError("ineligible class counts changed")
                ineligible.append({"subject": sid, "class_counts": new["class_counts"]})
                continue
            if new["status"] != "complete":
                raise RuntimeError(f"incomplete model: {family}/{sid}")
            if new["labels"] != old["labels"] or new["class_counts"] != old["class_counts"]:
                raise RuntimeError("labels or class counts changed")
            if new["endpoint"] != ENDPOINT[family] or new["decoder"] != DECODER[family]:
                raise RuntimeError("endpoint/decoder mismatch")
            if len(new["folds"]) != 4 or len(old["folds"]) != 4:
                raise RuntimeError("not four folds")
            for a, b in zip(new["folds"], old["folds"]):
                if a["train_idx"] != b["train_idx"] or a["test_idx"] != b["test_idx"]:
                    raise RuntimeError("outer-fold geometry changed")
            completed.append({"subject": sid,
                              "corrected_macro_f1": float(new["macro_f1"]),
                              "old_contaminated_macro_f1": float(old["macro_f1"]),
                              "class_counts": new["class_counts"]})
        scores = [x["corrected_macro_f1"] for x in completed]
        old_scores = [x["old_contaminated_macro_f1"] for x in completed]
        families[family] = {"endpoint": ENDPOINT[family], "decoder": DECODER[family],
                            "n_eligible": len(completed),
                            "n_ineligible": len(ineligible),
                            "corrected_mean_macro_f1": float(np.mean(scores)),
                            "old_contaminated_mean_macro_f1": float(np.mean(old_scores)),
                            "corrected_subjects_at_least_0_55": sum(x >= 0.55 for x in scores),
                            "clean_carrier_pass": float(np.mean(scores)) >= 0.55,
                            "completed_subjects": completed,
                            "ineligible_subjects": ineligible}
    passes = [family for family, row in families.items() if row["clean_carrier_pass"]]
    advance = (len(passes) >= 3 and
               {ENDPOINT[x] for x in passes} == {"V", "A"} and
               {DECODER[x] for x in passes} == {"TSception", "DeepConvNet"})
    payload = {"amendment_id": AMENDMENT,
               "stage": "full corrected FACED development clean-carrier screen",
               "subjects": subjects, "families": families,
               "passing_families": passes, "n_passing_families": len(passes),
               "advance_to_development_denoising_grid": advance,
               "confirmation_access": False,
               "old_cache_status": "contaminated by prefilter/resample boundary transient"}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# FACED filter-first corrected clean-waveform development screen", "",
             "The old late32 scores are a technical reference only because their "
             "preprocessing produced large boundary transients. Each subject, not each "
             "4-second segment, is the independent unit.", "",
             "| Family | Eligible n | Old contaminated F1 | Corrected F1 | Clean gate |",
             "|---|---:|---:|---:|:---:|"]
    for family in FAMILIES:
        row = families[family]
        lines.append(f"| {family} | {row['n_eligible']} | "
                     f"{row['old_contaminated_mean_macro_f1']:.4f} | "
                     f"{row['corrected_mean_macro_f1']:.4f} | "
                     f"{'PASS' if row['clean_carrier_pass'] else 'FAIL'} |")
    lines.extend(["", f"Predeclared clean-carrier screen: "
                  f"{'PASS' if advance else 'FAIL'} ({len(passes)}/4 families).", "",
                  "This is development-only clean decoding, not a denoising recovery "
                  "or independent FACED confirmation result.", ""])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
