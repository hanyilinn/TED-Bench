#!/usr/bin/env python3
"""Post-confirmation diagnostic audit; does not alter the frozen decision."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
NOISES = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 5.0)


def mean(values):
    return float(np.mean(list(values)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--manifests", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    summary = json.loads(a.summary.read_text(encoding="utf-8"))
    manifests = [json.loads(path.read_text(encoding="utf-8"))
                 for path in sorted(a.manifests.glob("sub*.json"))]
    if len(manifests) != 20 or any(m.get("status") != "complete" for m in manifests):
        raise RuntimeError("expected 20 complete confirmation manifests")

    audit = {"n_subjects": len(manifests), "families": {}}
    for family in FAMILIES:
        clean = {str(m["subject"]): m["clean"][family]["macro_f1"]
                 for m in manifests}
        by_den = defaultdict(lambda: defaultdict(list))
        by_noise = defaultdict(lambda: defaultdict(list))
        by_snr = defaultdict(lambda: defaultdict(list))
        by_den_noise = defaultdict(lambda: defaultdict(list))
        subject_degradation = defaultdict(list)
        subject_recovery = defaultdict(list)
        for m in manifests:
            subject = str(m["subject"])
            for cell in m["cells"].values():
                den, noise = cell["denoiser"], cell["noise"]
                snr = float(cell["snr_db"])
                noisy = cell["noisy"][family]["macro_f1"]
                processed = cell["processed"][family]["macro_f1"]
                degradation = clean[subject] - noisy
                recovery = processed - noisy
                subject_degradation[subject].append(degradation)
                subject_recovery[subject].append(recovery)
                by_den[den][subject].append(recovery)
                by_noise[noise][subject].append(recovery)
                by_snr[snr][subject].append(recovery)
                by_den_noise[f"{den}|{noise}"][subject].append(recovery)

        def summarize(groups):
            out = {}
            for key, subject_values in groups.items():
                values = {subject: mean(v) for subject, v in subject_values.items()}
                out[str(key)] = {
                    "mean_recovery": mean(values.values()),
                    "positive_subjects": sum(v > 0 for v in values.values()),
                    "negative_subjects": sorted(
                        [int(s) for s, v in values.items() if v <= 0]),
                    "subject_values": values,
                }
            return out

        subject_rows = {
            subject: {
                "clean": clean[subject],
                "degradation": mean(subject_degradation[subject]),
                "recovery": mean(subject_recovery[subject]),
            }
            for subject in clean
        }
        clean_values = list(clean.values())
        gate = summary["families"][family]
        audit["families"][family] = {
            "frozen_confirmation_pass": gate["confirmation_pass"],
            "gate_margins": {
                "clean_minus_0.55": gate["mean_clean"] - 0.55,
                "degradation_minus_0.03": gate["mean_degradation"] - 0.03,
                "recovery_minus_0.015": gate["mean_recovery"] - 0.015,
                "positive_subjects_minus_15": gate["positive_subjects"] - 15,
                "positive_denoisers_minus_2": gate["positive_denoisers"] - 2,
            },
            "clean_distribution": {
                "mean": mean(clean_values), "median": float(np.median(clean_values)),
                "min": min(clean_values), "max": max(clean_values),
                "subjects_at_or_above_0.55": sum(v >= 0.55 for v in clean_values),
            },
            "by_denoiser": summarize(by_den),
            "by_artifact": summarize(by_noise),
            "by_snr_db": summarize(by_snr),
            "by_denoiser_artifact": summarize(by_den_noise),
            "subject_rows": subject_rows,
            "lowest_recovery_subjects": sorted(
                ({"subject": int(s), **row} for s, row in subject_rows.items()),
                key=lambda row: row["recovery"])[:8],
        }

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "failure_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    lines = [
        "# DEAP v3 confirmation failure audit", "",
        "This is a post-confirmation diagnostic. It does not change the frozen confirmation decision.", "",
        "| Family | Clean margin | Degradation margin | Recovery margin | Positive-subject margin | Main failing strata |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for family in FAMILIES:
        row = audit["families"][family]
        margin = row["gate_margins"]
        strata = []
        for noise, item in row["by_artifact"].items():
            if item["mean_recovery"] <= 0 or item["positive_subjects"] < 12:
                strata.append(f"{noise}:{item['mean_recovery']:.3f}/{item['positive_subjects']}+")
        lines.append(
            f"| {family} | {margin['clean_minus_0.55']:+.4f} | "
            f"{margin['degradation_minus_0.03']:+.4f} | "
            f"{margin['recovery_minus_0.015']:+.4f} | "
            f"{margin['positive_subjects_minus_15']:+d} | "
            f"{', '.join(strata) if strata else 'none'} |")
    lines.extend(["", "## Recovery by denoiser", "",
                  "| Family | EEGDnet | EEGIFNet | SimpleCNN |", "|---|---:|---:|---:|"])
    for family in FAMILIES:
        row = audit["families"][family]["by_denoiser"]
        lines.append("| " + family + " | " + " | ".join(
            f"{row[den]['mean_recovery']:.4f} ({row[den]['positive_subjects']}/20)"
            for den in DENOISERS) + " |")
    lines.extend(["", "## Recovery by artifact", "",
                  "| Family | EOG | EMG | ECG | motion |", "|---|---:|---:|---:|---:|"])
    for family in FAMILIES:
        row = audit["families"][family]["by_artifact"]
        lines.append("| " + family + " | " + " | ".join(
            f"{row[noise]['mean_recovery']:.4f} ({row[noise]['positive_subjects']}/20)"
            for noise in NOISES) + " |")
    lines.extend(["", "## Recovery by SNR", "",
                  "| Family | -5 dB | 0 dB | 5 dB |", "|---|---:|---:|---:|"])
    for family in FAMILIES:
        row = audit["families"][family]["by_snr_db"]
        lines.append("| " + family + " | " + " | ".join(
            f"{row[str(snr)]['mean_recovery']:.4f} ({row[str(snr)]['positive_subjects']}/20)"
            for snr in SNRS) + " |")
    (a.out / "FAILURE_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
