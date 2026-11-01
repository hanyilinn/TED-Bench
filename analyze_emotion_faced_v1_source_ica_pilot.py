#!/usr/bin/env python3
"""Matched late32 versus source-inspired ICA FACED development pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PILOT = ("sub-000", "sub-001", "sub-041")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ica-cache-root", type=Path, required=True)
    p.add_argument("--late-cache-root", type=Path, required=True)
    p.add_argument("--ica-model-root", type=Path, required=True)
    p.add_argument("--late-model-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    families = {}
    all_deltas = []
    quality = {}
    for sid in PILOT:
        metadata = json.loads((args.ica_cache_root / f"{sid}.json").read_text(encoding="utf-8"))
        trials = metadata["trial_audits"]
        if len(trials) != 28 or metadata["subject"] != sid:
            raise RuntimeError(f"invalid ICA metadata for {sid}")
        nonconverged = [row for row in trials
                        if any("did not converge" in warning.lower()
                               for warning in row["warnings"])]
        quality[sid] = {
            "n_trials": 28,
            "n_fastica_nonconverged": len(nonconverged),
            "n_fit_at_iteration_cap": sum(row["fit_iterations"] >= 400 for row in trials),
            "trials_with_excluded_component": metadata["trials_with_excluded_component"],
            "total_excluded_components": metadata["total_excluded_components"],
        }
        with np.load(args.ica_cache_root / f"{sid}.npz", allow_pickle=False) as cleaned:
            with np.load(args.late_cache_root / f"{sid}.npz", allow_pickle=False) as original:
                for key in ("labels_V", "labels_A", "ratings_V", "ratings_A", "channels"):
                    if not np.array_equal(cleaned[key], original[key]):
                        raise RuntimeError(f"ICA/source metadata mismatch {sid}/{key}")
    for family in FAMILIES:
        rows = {}
        for sid in PILOT:
            ica = json.loads((args.ica_model_root / "clean" / family / sid / "summary.json").read_text(encoding="utf-8"))
            late = json.loads((args.late_model_root / "clean" / family / sid / "summary.json").read_text(encoding="utf-8"))
            if (ica["status"] != "complete" or late["status"] != "complete" or
                    ica["labels"] != late["labels"] or
                    ica["class_counts"] != late["class_counts"]):
                raise RuntimeError(f"invalid matched ICA/late32 model {family}/{sid}")
            delta = ica["macro_f1"] - late["macro_f1"]
            rows[sid] = {
                "ica_macro_f1": ica["macro_f1"],
                "late32_macro_f1": late["macro_f1"],
                "paired_delta": delta,
            }
            all_deltas.append(delta)
        ica_mean = float(np.mean([x["ica_macro_f1"] for x in rows.values()]))
        late_mean = float(np.mean([x["late32_macro_f1"] for x in rows.values()]))
        families[family] = {
            "mean_ica_macro_f1": ica_mean,
            "mean_late32_macro_f1": late_mean,
            "mean_paired_delta": ica_mean - late_mean,
            "positive_subjects": sum(x["paired_delta"] > 0 for x in rows.values()),
            "clean_min_0_55_met": ica_mean >= 0.55,
            "subject_rows": rows,
        }
    passed = [f for f, r in families.items() if r["clean_min_0_55_met"]]
    pooled = float(np.mean(all_deltas))
    quality_valid = all(row["n_fastica_nonconverged"] == 0 for row in quality.values())
    advance = (quality_valid and len(passed) >= 3 and pooled >= 0.03 and
               {f[0] for f in passed} == {"V", "A"} and
               {f.split("_")[1] for f in passed} == {"TS", "DC"})
    payload = {
        "amendment_id": "emotion_faced_v1_source_inspired_ica_pilot_20260926",
        "stage": "FACED development pilot only", "confirmation_access": False,
        "families": families, "pooled_mean_paired_delta": pooled,
        "ica_quality_by_subject": quality,
        "ica_quality_valid": quality_valid,
        "clean_passed_families": passed,
        "pilot_advance_to_full_development": advance,
        "note": "Source-inspired ICA from a 30-channel, already average-referenced, 128-Hz cache is not an exact reproduction of the authors' preprocessing.",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED source-inspired ocular-ICA development pilot", "",
             "Three development subjects, same last32-second trials and fixed-epoch waveform decoders. "
             "This is not the authors' exact preprocessing or independent confirmation. "
             "ICA convergence quality is a hard prerequisite for advancing this arm.", "",
             "| Subject | FastICA nonconverged trials | Fits at 400-iteration cap | Trials with excluded components |",
             "|---|---:|---:|---:|"]
    for sid, row in quality.items():
        lines.append(f"| {sid} | {row['n_fastica_nonconverged']}/28 | "
                     f"{row['n_fit_at_iteration_cap']}/28 | "
                     f"{row['trials_with_excluded_component']}/28 |")
    lines.extend(["", f"ICA quality gate: {'PASS' if quality_valid else 'FAIL'}; "
                  "scores below are diagnostics only when quality fails.", "",
             "| Family | Late32 macro-F1 | ICA macro-F1 | Paired delta | Positive subjects | >=0.55? |",
             "|---|---:|---:|---:|---:|:---:|"])
    for family, row in families.items():
        lines.append(f"| {family} | {row['mean_late32_macro_f1']:.4f} | "
                     f"{row['mean_ica_macro_f1']:.4f} | {row['mean_paired_delta']:+.4f} | "
                     f"{row['positive_subjects']}/3 | "
                     f"{'yes' if row['clean_min_0_55_met'] else 'no'} |")
    lines.extend(["", f"Pooled paired delta: {pooled:+.4f}; "
                  f"eligible passing families: {len(passed)}/4; "
                  f"pilot advance screen: {'PASS' if advance else 'FAIL'}.", ""])
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
