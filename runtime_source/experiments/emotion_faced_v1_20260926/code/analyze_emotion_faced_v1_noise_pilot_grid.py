#!/usr/bin/env python3
"""Summarize the FACED three-subject development noise probe without gate claims."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SUBJECTS = ("sub-000", "sub-001", "sub-041")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
NOISES = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5, 0, 5)
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")


def avg(values):
    return float(np.mean(list(values)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    records = {}
    for sid in SUBJECTS:
        for noise in NOISES:
            for snr in SNRS:
                path = args.input_root / f"{sid}_{noise}_{snr}.json"
                row = json.loads(path.read_text(encoding="utf-8"))
                if row["subject"] != sid or row["noise"] != noise or float(row["snr_db"]) != snr:
                    raise RuntimeError(f"cell identity mismatch: {path}")
                if set(row["denoisers"]) != set(DENOISERS):
                    raise RuntimeError(f"incomplete denoiser cell: {path}")
                records[sid, noise, snr] = row
    families = {}
    for family in FAMILIES:
        subject_rows = {}
        for sid in SUBJECTS:
            clean_values = []
            degradation, recovery = [], []
            by_noise, by_denoiser = {}, {}
            for noise in NOISES:
                noise_d, noise_r = [], []
                for snr in SNRS:
                    row = records[sid, noise, snr]
                    clean = row["clean"][family]["macro_f1"]
                    noisy = row["noisy"][family]["macro_f1"]
                    clean_values.append(clean)
                    noise_d.append(clean - noisy)
                    degradation.append(clean - noisy)
                    for denoiser in DENOISERS:
                        processed = row["denoisers"][denoiser]["processed"][family]["macro_f1"]
                        value = processed - noisy
                        recovery.append(value)
                        noise_r.append(value)
                        by_denoiser.setdefault(denoiser, []).append(value)
                by_noise[noise] = {"degradation": avg(noise_d), "recovery": avg(noise_r)}
            if max(clean_values) - min(clean_values) > 1e-9:
                raise RuntimeError(f"inconsistent clean score: {sid} {family}")
            subject_rows[sid] = {"clean": clean_values[0],
                                 "degradation": avg(degradation),
                                 "recovery": avg(recovery),
                                 "by_noise": by_noise,
                                 "by_denoiser_recovery": {d: avg(by_denoiser[d]) for d in DENOISERS}}
        den_avg = {d: avg(subject_rows[s]["by_denoiser_recovery"][d] for s in SUBJECTS)
                   for d in DENOISERS}
        families[family] = {
            "mean_clean": avg(subject_rows[s]["clean"] for s in SUBJECTS),
            "mean_degradation": avg(subject_rows[s]["degradation"] for s in SUBJECTS),
            "mean_recovery": avg(subject_rows[s]["recovery"] for s in SUBJECTS),
            "positive_recovery_subjects": sum(subject_rows[s]["recovery"] > 0 for s in SUBJECTS),
            "positive_recovery_denoisers": sum(value > 0 for value in den_avg.values()),
            "denoiser_recovery": den_avg,
            "by_noise": {noise: {
                "mean_degradation": avg(subject_rows[s]["by_noise"][noise]["degradation"] for s in SUBJECTS),
                "mean_recovery": avg(subject_rows[s]["by_noise"][noise]["recovery"] for s in SUBJECTS),
            } for noise in NOISES},
            "subject_rows": subject_rows,
        }
    payload = {"stage": "exploratory FACED 3-subject development pilot",
               "not_confirmation": True, "subjects": list(SUBJECTS),
               "noise_types": list(NOISES), "snr_db": list(SNRS),
               "denoisers": list(DENOISERS), "families": families}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = ["# FACED 3-subject exploratory noise/denoising pilot", "",
             "All 4 artifacts × 3 SNRs × 3 frozen DEAP denoisers. Each subject is averaged first. "
             "Three subjects cannot establish the planned gate or statistical significance.", "",
             "| Family | Clean | Clean−noisy | Denoised−noisy | Positive subjects | Positive denoisers |",
             "|---|---:|---:|---:|---:|---:|"]
    for family in FAMILIES:
        row = families[family]
        lines.append(f"| {family} | {row['mean_clean']:.4f} | {row['mean_degradation']:.4f} | "
                     f"{row['mean_recovery']:.4f} | {row['positive_recovery_subjects']}/3 | "
                     f"{row['positive_recovery_denoisers']}/3 |")
    lines.append("")
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
