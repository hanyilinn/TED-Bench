#!/usr/bin/env python3
"""Verify complete FACED filter-order correction on all frozen development subjects."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


AMENDMENT = "emotion_faced_v1_filter_first_correction_20260926"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise RuntimeError("unexpected frozen development allocation")
    rows = []
    for sid in subjects:
        manifest = json.loads((args.cache_root / f"{sid}.json")
                              .read_text(encoding="utf-8"))
        if (manifest.get("status") != "complete" or
                manifest.get("amendment_id") != AMENDMENT or
                not manifest.get("same_labels_ratings_video_order_and_source_samples") or
                not manifest.get("edge_quality_gate_pass") or
                not (args.cache_root / f"{sid}.npz").is_file()):
            raise RuntimeError(f"incomplete corrected cache: {sid}")
        old = manifest["original_edge_stats"]
        new = manifest["corrected_edge_stats"]
        if new["median_initial_to_center"] > 5 or new["max_initial_to_center"] > 20:
            raise RuntimeError(f"failed corrected edge gate: {sid}")
        rows.append({"subject": sid, "old_median_initial_to_center":
                     old["median_initial_to_center"],
                     "corrected_median_initial_to_center":
                     new["median_initial_to_center"],
                     "old_clean_rms_uv": old["clean_rms_uv"],
                     "corrected_clean_rms_uv": new["clean_rms_uv"],
                     "label_counts": manifest["label_counts"]})
    result = {"amendment_id": AMENDMENT,
              "stage": "complete 20-subject development signal-quality gate",
              "subjects": subjects, "n_subjects": len(rows),
              "all_quality_gates_pass": True,
              "confirmation_access": False,
              "mean_old_edge_ratio": float(np.mean([x["old_median_initial_to_center"]
                                                      for x in rows])),
              "mean_corrected_edge_ratio": float(np.mean([
                  x["corrected_median_initial_to_center"] for x in rows])),
              "n_old_edge_ratio_over_5": sum(x["old_median_initial_to_center"] > 5
                                             for x in rows),
              "n_corrected_edge_ratio_over_5": sum(
                  x["corrected_median_initial_to_center"] > 5 for x in rows),
              "subject_rows": rows}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# FACED filter-first corrected development cache quality", "",
             "All 20 metadata-frozen development subjects; confirmation and reserve EEG "
             "remain unopened. Scores below diagnose signal geometry, not task utility.", "",
             "| Subject | Old initial/center | Corrected initial/center | Old RMS µV | Corrected RMS µV |",
             "|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['subject']} | {row['old_median_initial_to_center']:.2f} | "
                     f"{row['corrected_median_initial_to_center']:.2f} | "
                     f"{row['old_clean_rms_uv']:.2f} | {row['corrected_clean_rms_uv']:.2f} |")
    lines.extend(["", f"Old edge-ratio >5: {result['n_old_edge_ratio_over_5']}/20; "
                  f"corrected: {result['n_corrected_edge_ratio_over_5']}/20.", "",
                  "The previous FACED late32 waveform scores used a contaminated signal "
                  "representation and should not be treated as definitive clean-carrier evidence. "
                  "A new decoder screen is required before denoising claims.", "",
                  "Method note: scientific-critical-thinking was used to separate this "
                  "observed signal-quality defect from untested decoder benefit. "
                  "Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. "
                  "(2026). Scientific Agent Skills: A Library of Procedural Knowledge "
                  "for Research Agents. arXiv:2609.00065. "
                  "https://doi.org/10.48550/arXiv.2609.00065", ""])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"[filter-first] quality PASS 20/20, old edge >5 "
          f"{result['n_old_edge_ratio_over_5']}/20, corrected "
          f"{result['n_corrected_edge_ratio_over_5']}/20", flush=True)


if __name__ == "__main__":
    main()
