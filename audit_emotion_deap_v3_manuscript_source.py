#!/usr/bin/env python3
"""Recompute DEAP v3 confirmation statistics and compare the draft table.

This is a computational consistency audit, not independent data collection or
human scientific verification. It reads only the frozen server summary copy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
DECODERS = {"TS": "TSception", "DC": "DeepConvNet"}
NOISES = ("EOG", "EMG", "ECG", "motion")
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")


def stable_seed(*parts: object) -> int:
    raw = "/".join(map(str, parts)).encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)


def bootstrap_ci(values: list[float], seed: int) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(arr, size=(20000, len(arr)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def signed_rank(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if np.allclose(arr, 0):
        return 1.0
    return float(wilcoxon(arr, alternative="two-sided", zero_method="wilcox").pvalue)


def close(actual: float, expected: float, description: str, atol: float = 1e-12) -> None:
    if not np.isclose(actual, expected, atol=atol, rtol=0):
        raise RuntimeError(f"{description}: {actual} != {expected}")


def display_matches(actual: float, shown: str, description: str) -> None:
    value = float(shown)
    digits = len(shown.split(".", maxsplit=1)[1]) if "." in shown else 0
    tolerance = 0.5 * 10 ** (-digits) + 1e-12
    close(actual, value, description, atol=tolerance)


def parse_table(path: Path) -> dict[str, list[str]]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^(V|A)\s*&\s*(TSception|DeepConvNet)\s*&", line)
        if not match:
            continue
        family = f"{match.group(1)}_{'TS' if match.group(2) == 'TSception' else 'DC'}"
        if family in rows:
            raise RuntimeError(f"duplicate manuscript table row: {family}")
        rows[family] = [cell.strip().replace("$", "") for cell in line.split("&")]
    if set(rows) != set(FAMILIES):
        raise RuntimeError(f"manuscript table families mismatch: {set(rows)}")
    return rows


def check_table(family: str, row: dict, cells: list[str]) -> None:
    if len(cells) != 9:
        raise RuntimeError(f"unexpected table column count for {family}: {len(cells)}")
    display_matches(row["mean_clean"], cells[2], f"{family} table clean")
    for key, cell in (("degradation", cells[3]), ("recovery", cells[4])):
        numbers = re.findall(r"-?\d+\.\d+", cell)
        if len(numbers) != 3:
            raise RuntimeError(f"{family} table {key} estimate/interval malformed")
        display_matches(row[f"mean_{key}"], numbers[0], f"{family} table {key} mean")
        for index, number in enumerate(numbers[1:]):
            display_matches(row[f"{key}_ci95"][index], number, f"{family} table {key} CI {index}")
    display_matches(row["recovery_wilcoxon_p_holm"], cells[5], f"{family} table Holm p")
    if cells[6] != f"{row['positive_subjects']}/{row['n_subjects']}":
        raise RuntimeError(f"{family} table positive-subject count mismatch")
    if cells[7] != ("Yes" if row["confirmation_pass"] else "No"):
        raise RuntimeError(f"{family} table strict-pass mismatch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--failure-audit", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
    if summary["amendment_id"] != amendment["amendment_id"]:
        raise RuntimeError("summary/amendment identity mismatch")
    if summary["bootstrap_resamples"] != 20000 or summary["independent_unit"] != "subject":
        raise RuntimeError("unexpected inference protocol")
    subjects = summary["subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise RuntimeError("unexpected confirmation subject count")
    if subjects != amendment["confirmation_subjects"]:
        raise RuntimeError("confirmation subject allocation mismatch")
    if set(subjects) & set(amendment["seen_development_subjects"]):
        raise RuntimeError("development and confirmation subjects overlap")
    if len(set(amendment["seen_development_subjects"])) != 12:
        raise RuntimeError("development allocation is not 12 distinct subjects")
    expected_cells = {f"{den}|{noise}" for den in DENOISERS for noise in NOISES}
    if set(summary["alpha_by_denoiser_noise_locked"]) != expected_cells:
        raise RuntimeError("locked denoiser/artifact coefficient grid incomplete")
    for cell, expected in amendment["locked_alpha_by_denoiser_artifact"].items():
        close(summary["alpha_by_denoiser_noise_locked"][cell], expected, f"locked alpha {cell}")
    gate = amendment["family_pass"]
    for fragment in ("clean >= 0.55", "degradation >= 0.03", "recovery >= 0.015", "Holm p < 0.05", ">=15/20 positive subjects", ">=2/3 positive denoisers"):
        if fragment not in gate:
            raise RuntimeError(f"expected frozen gate fragment absent: {fragment}")
    table_rows = parse_table(args.table)
    if set(summary["families"]) != set(FAMILIES):
        raise RuntimeError("unexpected endpoint-decoder families")

    audit_rows = {}
    raw_p = {}
    for family in FAMILIES:
        row = summary["families"][family]
        endpoint, decoder_short = family.split("_")
        if row["endpoint"] != endpoint or row["decoder"] != DECODERS[decoder_short]:
            raise RuntimeError(f"family metadata mismatch: {family}")
        subject_rows = row["subject_rows"]
        if set(map(int, subject_rows)) != set(subjects) or row["n_subjects"] != 20:
            raise RuntimeError(f"subject-row coverage mismatch: {family}")
        clean = [item["clean"] for item in subject_rows.values()]
        degradation = [item["degradation"] for item in subject_rows.values()]
        recovery = [item["recovery"] for item in subject_rows.values()]
        for name, values in (("clean", clean), ("degradation", degradation), ("recovery", recovery)):
            close(float(np.mean(values)), row[f"mean_{name}"], f"{family} mean {name}")
        for name, values in (("degradation", degradation), ("recovery", recovery)):
            seed = stable_seed(20260926, family, name)
            expected_ci = bootstrap_ci(values, seed)
            for index in (0, 1):
                close(expected_ci[index], row[f"{name}_ci95"][index], f"{family} {name} CI {index}")
        close(signed_rank(degradation), row["degradation_wilcoxon_p"], f"{family} degradation p")
        raw_p[family] = signed_rank(recovery)
        close(raw_p[family], row["recovery_wilcoxon_p_raw"], f"{family} recovery raw p")
        if sum(value > 0 for value in recovery) != row["positive_subjects"]:
            raise RuntimeError(f"{family} positive-subject count mismatch")
        for den in DENOISERS:
            values = [item["denoiser_recovery"][den] for item in subject_rows.values()]
            close(float(np.mean(values)), row["denoiser_recovery"][den], f"{family} {den} mean")
        if sum(value > 0 for value in row["denoiser_recovery"].values()) != row["positive_denoisers"]:
            raise RuntimeError(f"{family} positive-denoiser count mismatch")
        close(float(np.mean(list(row["denoiser_recovery"].values()))), row["mean_recovery"], f"{family} denoiser-average recovery")
        audit_rows[family] = {
            "n_subjects": 20,
            "mean_clean": row["mean_clean"],
            "mean_degradation": row["mean_degradation"],
            "mean_recovery": row["mean_recovery"],
            "positive_subjects": row["positive_subjects"],
            "positive_denoisers": row["positive_denoisers"],
        }

    adjusted = {}
    running = 0.0
    for index, family in enumerate(sorted(raw_p, key=raw_p.get)):
        running = max(running, min(1.0, (len(raw_p) - index) * raw_p[family]))
        adjusted[family] = running
    passes = []
    for family in FAMILIES:
        row = summary["families"][family]
        close(adjusted[family], row["recovery_wilcoxon_p_holm"], f"{family} Holm p")
        passed = (
            row["mean_clean"] >= 0.55
            and row["mean_degradation"] >= 0.03 and row["degradation_ci95"][0] > 0
            and row["mean_recovery"] >= 0.015 and row["recovery_ci95"][0] > 0
            and adjusted[family] < 0.05
            and row["positive_subjects"] >= 15 and row["positive_denoisers"] >= 2
        )
        if passed != row["confirmation_pass"]:
            raise RuntimeError(f"{family} frozen family-gate mismatch")
        if passed:
            passes.append(family)
        check_table(family, row, table_rows[family])
        audit_rows[family]["holm_p"] = adjusted[family]
        audit_rows[family]["strict_pass"] = passed
    if summary["passed_families"] != len(passes) or passes != ["V_TS"]:
        raise RuntimeError("unexpected strict-gate result")
    if summary["task_level_confirmation_pass"] is not False:
        raise RuntimeError("strict task gate unexpectedly passed")
    stratified_checked = False
    if args.failure_audit is not None:
        failure = json.loads(args.failure_audit.read_text(encoding="utf-8"))
        if failure["n_subjects"] != 20 or set(failure["families"]) != set(FAMILIES):
            raise RuntimeError("post-confirmation diagnostic coverage mismatch")
        for family in FAMILIES:
            reference = summary["families"][family]
            diagnosis = failure["families"][family]
            if diagnosis["frozen_confirmation_pass"] != reference["confirmation_pass"]:
                raise RuntimeError(f"{family} post-confirmation frozen decision mismatch")
            for sid, subject_row in diagnosis["subject_rows"].items():
                for metric in ("clean", "degradation", "recovery"):
                    close(subject_row[metric], reference["subject_rows"][sid][metric], f"{family} diagnostic {sid} {metric}")
            for category, expected_keys in (
                ("by_denoiser", DENOISERS),
                ("by_artifact", NOISES),
                ("by_snr_db", ("-5.0", "0.0", "5.0")),
            ):
                strata = diagnosis[category]
                if set(strata) != set(expected_keys):
                    raise RuntimeError(f"{family} {category} strata mismatch")
                close(
                    float(np.mean([strata[key]["mean_recovery"] for key in expected_keys])),
                    reference["mean_recovery"],
                    f"{family} {category} weighted aggregate",
                )
                for key in expected_keys:
                    subject_values = strata[key]["subject_values"]
                    if set(map(int, subject_values)) != set(subjects):
                        raise RuntimeError(f"{family} {category}/{key} subject coverage mismatch")
                    close(float(np.mean(list(subject_values.values()))), strata[key]["mean_recovery"], f"{family} {category}/{key} mean")
                    if sum(value > 0 for value in subject_values.values()) != strata[key]["positive_subjects"]:
                        raise RuntimeError(f"{family} {category}/{key} positive count mismatch")
            for den in DENOISERS:
                close(diagnosis["by_denoiser"][den]["mean_recovery"], reference["denoiser_recovery"][den], f"{family} {den} diagnostic match")
        stratified_checked = True
    result = {
        "status": "PASS: numerical and frozen-gate consistency only",
        "authoritative_summary_sha256": hashlib.sha256(args.summary.read_bytes()).hexdigest(),
        "development_subjects": len(amendment["seen_development_subjects"]),
        "confirmation_subjects": len(subjects),
        "checked_families": list(FAMILIES),
        "passed_families": passes,
        "strict_task_gate": False,
        "post_confirmation_stratified_diagnostic_consistency": stratified_checked,
        "family_rows": audit_rows,
        "scope_limit": "Does not establish raw-data fidelity, valid source licensing, or accountable-human scientific verification.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
