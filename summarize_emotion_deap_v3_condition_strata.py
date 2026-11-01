#!/usr/bin/env python3
"""Complete descriptive 144-cell DEAP v3 condition table from frozen observations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 5.0)
ANALYSIS_ID = "emotion_deap_v3_condition_strata_descriptive_20260927"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--previous-48", type=Path, required=True)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--posthoc", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    qa = json.loads(args.qa.read_text(encoding="utf-8"))
    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    posthoc = json.loads(args.posthoc.read_text(encoding="utf-8"))
    require(plan.get("analysis_id") == ANALYSIS_ID and plan.get("new_hypothesis_tests") is False
            and plan.get("confirmation_rerun") is False, "not the descriptive plan")
    require(qa.get("status") == "PASS"
            and qa["sha256"]["subject_table"] == sha256(args.observations)
            and qa["sha256"]["frozen_summary"] == sha256(args.frozen),
            "audited source hashes differ")
    require(frozen.get("confirmation") is True and frozen.get("passed_families") == 1
            and frozen.get("task_level_confirmation_pass") is False,
            "strict DEAP confirmation state changed")
    subjects = sorted(int(s) for s in frozen["subjects"])
    require(len(subjects) == len(set(subjects)) == 20, "not 20 unique participants")

    observations = read_csv(args.observations)
    require(len(observations) == 2880, "not the full 2,880 observations")
    cells: dict[tuple[str, str, str, float], dict[int, dict]] = defaultdict(dict)
    family_subject: dict[tuple[str, int], list[dict]] = defaultdict(list)
    clean_reference: dict[tuple[str, int], float] = {}
    noisy_reference: dict[tuple[str, str, float, int], float] = {}
    for item in observations:
        subject = int(item["subject"])
        family, denoiser, artifact = item["family"], item["denoiser"], item["artifact"]
        snr = float(item["snr_db"])
        key = (family, denoiser, artifact, snr)
        require(subject in subjects and family in FAMILIES and denoiser in DENOISERS
                and artifact in ARTIFACTS and snr in SNRS and subject not in cells[key],
                f"unexpected or duplicate cell {key}/{subject}")
        values = {name: float(item[name]) for name in (
            "alpha", "clean_macro_f1", "noisy_macro_f1", "processed_macro_f1",
            "degradation", "recovery")}
        require(all(np.isfinite(list(values.values())))
                and all(0 <= values[name] <= 1 for name in (
                    "clean_macro_f1", "noisy_macro_f1", "processed_macro_f1"))
                and np.isclose(values["clean_macro_f1"] - values["noisy_macro_f1"],
                               values["degradation"], rtol=0, atol=1e-12)
                and np.isclose(values["processed_macro_f1"] - values["noisy_macro_f1"],
                               values["recovery"], rtol=0, atol=1e-12),
                f"invalid or inconsistent values {key}/{subject}")
        clean_key = (family, subject)
        noisy_key = (family, artifact, snr, subject)
        if clean_key in clean_reference:
            require(abs(clean_reference[clean_key] - values["clean_macro_f1"]) <= 1e-12,
                    f"clean comparator differs {clean_key}")
        else:
            clean_reference[clean_key] = values["clean_macro_f1"]
        if noisy_key in noisy_reference:
            require(abs(noisy_reference[noisy_key] - values["noisy_macro_f1"]) <= 1e-12,
                    f"noisy comparator differs across denoisers {noisy_key}")
        else:
            noisy_reference[noisy_key] = values["noisy_macro_f1"]
        cells[key][subject] = values
        family_subject[(family, subject)].append(values)
    require(len(cells) == 144 and all(set(unit) == set(subjects) for unit in cells.values()),
            "incomplete 144 x 20 cell matrix")
    require(all(len(family_subject[(family, subject)]) == 36
                for family in FAMILIES for subject in subjects),
            "subject/family condition count changed")

    for family in FAMILIES:
        for subject in subjects:
            prior = frozen["families"][family]["subject_rows"][str(subject)]
            values = family_subject[(family, subject)]
            require(np.isclose(np.mean([v["degradation"] for v in values]),
                               prior["degradation"], rtol=0, atol=1e-12)
                    and np.isclose(np.mean([v["recovery"] for v in values]),
                                   prior["recovery"], rtol=0, atol=1e-12),
                    f"frozen family effect mismatch {family}/{subject}")

    rows = []
    for family in FAMILIES:
        for denoiser in DENOISERS:
            for artifact in ARTIFACTS:
                for snr in SNRS:
                    key = (family, denoiser, artifact, snr)
                    unit = cells[key]
                    recovery = np.asarray([unit[s]["recovery"] for s in subjects], dtype=float)
                    degradation = np.asarray([unit[s]["degradation"] for s in subjects], dtype=float)
                    seed = int(hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:8], 16)
                    rng = np.random.default_rng(seed)
                    draws = rng.integers(0, 20, size=(20000, 20))
                    lo, hi = np.quantile(recovery[draws].mean(axis=1), (0.025, 0.975))
                    rows.append({
                        "family": family, "denoiser": denoiser, "artifact": artifact,
                        "snr_db": snr, "n_subjects": 20,
                        "mean_clean_macro_f1": float(np.mean([unit[s]["clean_macro_f1"] for s in subjects])),
                        "mean_noisy_macro_f1": float(np.mean([unit[s]["noisy_macro_f1"] for s in subjects])),
                        "mean_processed_macro_f1": float(np.mean([unit[s]["processed_macro_f1"] for s in subjects])),
                        "mean_degradation": float(degradation.mean()),
                        "mean_recovery": float(recovery.mean()),
                        "median_subject_recovery": float(np.median(recovery)),
                        "descriptive_bootstrap_ci95_low": float(lo),
                        "descriptive_bootstrap_ci95_high": float(hi),
                        "positive_subjects": int((recovery > 0).sum()),
                        "alpha_values": "|".join(str(v) for v in sorted({unit[s]["alpha"] for s in subjects})),
                        "strict_family_confirmation_pass": bool(frozen["families"][family]["confirmation_pass"]),
                    })
    previous = read_csv(args.previous_48)
    previous_map = {(r["family"], r["denoiser"], r["artifact"]): r for r in previous}
    require(len(previous_map) == 48, "previous 48-cell table changed")
    for family in FAMILIES:
        for denoiser in DENOISERS:
            for artifact in ARTIFACTS:
                unit = [r for r in rows if (r["family"], r["denoiser"], r["artifact"])
                        == (family, denoiser, artifact)]
                old = previous_map[(family, denoiser, artifact)]
                require(len(unit) == 3
                        and np.isclose(np.mean([r["mean_recovery"] for r in unit]),
                                       float(old["mean_recovery"]), rtol=0, atol=1e-12)
                        and np.isclose(np.mean([r["mean_degradation"] for r in unit]),
                                       float(old["mean_degradation"]), rtol=0, atol=1e-12),
                        f"48-cell aggregation mismatch {family}/{denoiser}/{artifact}")
        for snr in SNRS:
            unit = [r for r in rows if r["family"] == family and r["snr_db"] == snr]
            prior = posthoc["families"][family]["by_snr_db"][str(snr)]
            require(len(unit) == 12
                    and np.isclose(np.mean([r["mean_recovery"] for r in unit]),
                                   prior["mean_recovery"], rtol=0, atol=1e-12),
                    f"post-hoc SNR mismatch {family}/{snr}")

    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("refusing to replace prior condition-strata outputs")
    output.mkdir(parents=True, exist_ok=True)
    table_path = output / "denoiser_artifact_snr_summary.csv"
    write_csv(table_path, rows)
    by_family = {}
    lines = ["# DEAP v3 full condition-strata table — descriptive supplement", "",
             "All 144 endpoint–decoder × denoiser × artifact × SNR cells from the frozen 20-participant confirmation are retained in [the CSV](denoiser_artifact_snr_summary.csv). Each cell's effect is calculated within each participant before equal-weight averaging participants. Intervals are 20,000-resample **descriptive** participant-bootstrap percentiles; 144 intervals are not multiplicity-adjusted tests or a new family-selection rule.", "",
             "| Family | SNR −5 dB | SNR 0 dB | SNR +5 dB | Nonpositive cells / 36 |",
             "|---|---:|---:|---:|---:|"]
    for family in FAMILIES:
        unit = [r for r in rows if r["family"] == family]
        means = {str(s): float(np.mean([r["mean_recovery"] for r in unit if r["snr_db"] == s]))
                 for s in SNRS}
        nonpositive = sum(r["mean_recovery"] <= 0 for r in unit)
        by_family[family] = {"mean_recovery_by_snr": means,
                             "nonpositive_mean_recovery_cells": nonpositive,
                             "positive_mean_recovery_cells": 36 - nonpositive,
                             "strict_family_confirmation_pass": bool(frozen["families"][family]["confirmation_pass"])}
        lines.append(f"| {family} | {means['-5.0']:.4f} | {means['0.0']:.4f} | {means['5.0']:.4f} | {nonpositive}/36 |")
    lines += ["", "The A_DC row has no valid clean/degradation anchor. The prelocked DEAP strict composite remains **1/4**, regardless of positive descriptive cells. No cell-specific significance claims, tuning, threshold changes, or confirmation reruns were performed.", "",
              "Source: audited 2,880-row participant-condition table from the frozen 20 DEAP confirmation manifests. The 144-cell table aggregates exactly to the prior 48 denoiser–artifact values and post-hoc family×SNR means. Human author verification remains pending.", "",
              "Statistical reporting procedure: [Kassis et al., *Scientific Agent Skills* (2026)](https://doi.org/10.48550/arXiv.2609.00065).", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    audit = {"status": "PASS", "analysis_id": ANALYSIS_ID,
             "n_subjects": 20, "n_source_rows": 2880,
             "n_complete_condition_cells": 144, "n_subjects_per_cell": 20,
             "n_prior_48_cells_crosschecked": 48, "n_posthoc_family_snr_means_crosschecked": 12,
             "n_frozen_family_subject_effects_crosschecked": 80,
             "strict_passed_families": 1, "family_summary": by_family,
             "source_sha256": {"observations": sha256(args.observations),
                               "previous_48": sha256(args.previous_48),
                               "qa": sha256(args.qa), "frozen": sha256(args.frozen),
                               "posthoc": sha256(args.posthoc), "plan": sha256(args.plan)},
             "output_sha256": {"table": sha256(table_path),
                               "report": sha256(output / "REPORT.md")},
             "interpretation": "post-confirmation descriptive, not independent replication or multiplicity-controlled inference"}
    (output / "SOURCE_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "cells": len(rows), "families": by_family}, indent=2))


if __name__ == "__main__":
    main()
