#!/usr/bin/env python3
"""Descriptive clean-to-noisy anchor diagnosis from frozen DEAP v3 condition data.

No new model selection, subgroup test, or change to the prelocked confirmation gate.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


BASE = Path("paper_outputs/emotion_deap_v3_confirmation_20260926")
SOURCE = BASE / "figure_deap_v3_heterogeneity_20260927/subject_condition_effects.csv"
FROZEN = BASE / "authoritative_server_summary.json"
OUTPUT = BASE / "anchor_condition_diagnosis_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 5.0)


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise AssertionError(reason)


def mean(values) -> float:
    values = list(values)
    require(len(values) > 0, "empty mean")
    return sum(values) / len(values)


def close(a: float, b: float, reason: str, tolerance: float = 1e-10) -> None:
    require(abs(a - b) < tolerance, reason)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    require(frozen.get("confirmation") is True
            and frozen.get("independent_unit") == "subject", "frozen context")
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        raw = list(csv.DictReader(handle))
    require(len(raw) == 2880, "expected all 20 × 4 × 3 × 4 × 3 source cells")
    subjects = [int(sid) for sid in frozen["subjects"]]
    require(len(subjects) == len(set(subjects)) == 20, "frozen participant set")
    checks = 3
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    all_keys = set()
    for row in raw:
        sid = int(row["subject"])
        family, denoiser, artifact, snr = (row["family"], row["denoiser"],
                                           row["artifact"], float(row["snr_db"]))
        key = (sid, family, denoiser, artifact, snr)
        require(key not in all_keys, "duplicate source cell")
        all_keys.add(key)
        require(sid in subjects and family in FAMILIES and denoiser in DENOISERS
                and artifact in ARTIFACTS and snr in SNRS, "factor/participant identity")
        clean, noisy, processed = (float(row[f"{stage}_macro_f1"])
                                   for stage in ("clean", "noisy", "processed"))
        degradation, recovery = float(row["degradation"]), float(row["recovery"])
        close(degradation, clean - noisy, "degradation arithmetic")
        close(recovery, processed - noisy, "recovery arithmetic")
        locked_alpha = frozen["alpha_by_denoiser_noise_locked"][f"{denoiser}|{artifact}"]
        close(float(row["alpha"]), locked_alpha, "locked residual alpha")
        grouped[(sid, family, artifact, snr)].append({
            "denoiser": denoiser, "clean": clean, "noisy": noisy,
            "processed": processed, "degradation": degradation, "recovery": recovery})
        checks += 6
    require(len(all_keys) == 2880 and len(grouped) == 960, "complete source grid")
    checks += 2

    deduplicated = []
    for (sid, family, artifact, snr), cells in sorted(grouped.items()):
        require({cell["denoiser"] for cell in cells} == set(DENOISERS),
                "exact three denoisers")
        clean = cells[0]["clean"]
        noisy = cells[0]["noisy"]
        for cell in cells:
            close(cell["clean"], clean, "clean duplicated across denoisers")
            close(cell["noisy"], noisy, "noisy duplicated across denoisers")
        deduplicated.append({"subject": sid, "family": family, "artifact": artifact,
                             "snr_db": snr, "clean_macro_f1": clean,
                             "noisy_macro_f1": noisy,
                             "degradation": clean - noisy,
                             "mean_recovery_three_denoisers": mean(c["recovery"] for c in cells)})
        checks += 7
    subject_family: dict[tuple, list[dict]] = defaultdict(list)
    for row in deduplicated:
        subject_family[(row["subject"], row["family"])].append(row)
    require(len(subject_family) == 80, "subject-family groups")
    for (sid, family), rows in subject_family.items():
        require(len(rows) == 12, "subject-family condition count")
        close(mean(row["clean_macro_f1"] for row in rows),
              frozen["families"][family]["subject_rows"][str(sid)]["clean"],
              "frozen clean subject")
        close(mean(row["degradation"] for row in rows),
              frozen["families"][family]["subject_rows"][str(sid)]["degradation"],
              "frozen degradation subject")
        close(mean(row["mean_recovery_three_denoisers"] for row in rows),
              frozen["families"][family]["subject_rows"][str(sid)]["recovery"],
              "frozen recovery subject")
        checks += 4

    summaries = []
    for family in FAMILIES:
        member_rows = [row for row in deduplicated if row["family"] == family]
        close(mean(row["clean_macro_f1"] for row in member_rows),
              frozen["families"][family]["mean_clean"], "frozen family clean")
        close(mean(row["degradation"] for row in member_rows),
              frozen["families"][family]["mean_degradation"],
              "frozen family degradation")
        close(mean(row["mean_recovery_three_denoisers"] for row in member_rows),
              frozen["families"][family]["mean_recovery"],
              "frozen family recovery")
        checks += 3
        for artifact in ARTIFACTS:
            for snr in SNRS:
                selected = [row for row in member_rows if row["artifact"] == artifact
                            and row["snr_db"] == snr]
                require(len(selected) == 20
                        and {row["subject"] for row in selected} == set(subjects),
                        "20 independent subjects per condition")
                summaries.append({
                    "family": family, "artifact": artifact, "snr_db": snr,
                    "n_subjects": 20,
                    "mean_clean": mean(row["clean_macro_f1"] for row in selected),
                    "mean_noisy": mean(row["noisy_macro_f1"] for row in selected),
                    "mean_degradation": mean(row["degradation"] for row in selected),
                    "mean_recovery_three_denoisers": mean(
                        row["mean_recovery_three_denoisers"] for row in selected),
                    "positive_degradation_subjects": sum(
                        row["degradation"] > 0 for row in selected),
                    "positive_recovery_subjects": sum(
                        row["mean_recovery_three_denoisers"] > 0 for row in selected),
                    "joint_positive_subjects": sum(
                        row["degradation"] > 0
                        and row["mean_recovery_three_denoisers"] > 0 for row in selected)})
                checks += 1
    require(len(summaries) == 48, "48 family-artifact-SNR cells")
    checks += 1
    artifact_summaries = []
    for family in FAMILIES:
        for artifact in ARTIFACTS:
            per_subject = []
            for sid in subjects:
                rows = [row for row in deduplicated if row["family"] == family
                        and row["artifact"] == artifact and row["subject"] == sid]
                require(len(rows) == 3 and {row["snr_db"] for row in rows} == set(SNRS),
                        "artifact subject SNR coverage")
                per_subject.append({"degradation": mean(row["degradation"] for row in rows),
                                    "recovery": mean(
                                        row["mean_recovery_three_denoisers"] for row in rows)})
                checks += 1
            artifact_summaries.append({
                "family": family, "artifact": artifact, "n_subjects": 20,
                "mean_degradation": mean(row["degradation"] for row in per_subject),
                "mean_recovery_three_denoisers": mean(row["recovery"] for row in per_subject),
                "positive_degradation_subjects": sum(row["degradation"] > 0
                                                       for row in per_subject),
                "positive_recovery_subjects": sum(row["recovery"] > 0
                                                    for row in per_subject),
                "joint_positive_subjects": sum(row["degradation"] > 0
                                               and row["recovery"] > 0
                                               for row in per_subject)})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "subject_condition_anchor.csv", deduplicated,
              ["subject", "family", "artifact", "snr_db", "clean_macro_f1",
               "noisy_macro_f1", "degradation", "mean_recovery_three_denoisers"])
    write_csv(OUTPUT / "condition_anchor_summary.csv", summaries,
              ["family", "artifact", "snr_db", "n_subjects", "mean_clean",
               "mean_noisy", "mean_degradation", "mean_recovery_three_denoisers",
               "positive_degradation_subjects", "positive_recovery_subjects",
               "joint_positive_subjects"])
    write_csv(OUTPUT / "artifact_anchor_summary.csv", artifact_summaries,
              ["family", "artifact", "n_subjects", "mean_degradation",
               "mean_recovery_three_denoisers", "positive_degradation_subjects",
               "positive_recovery_subjects", "joint_positive_subjects"])
    audit = {"status": "PASS", "scope": "descriptive frozen-confirmation diagnosis only",
             "checks": checks, "n_source_rows": len(raw),
             "n_deduplicated_subject_conditions": len(deduplicated),
             "n_condition_summary_rows": len(summaries),
             "n_artifact_summary_rows": len(artifact_summaries),
             "n_subjects": len(subjects),
             "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
             "frozen_summary_sha256": hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
             "confirmation_gate_changed": False}
    (OUTPUT / "AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n",
                                            encoding="utf-8")
    print(json.dumps(audit, indent=2))
    for family in FAMILIES:
        rows = [r for r in artifact_summaries if r["family"] == family]
        print(f"{family}: " + ", ".join(
            f"{row['artifact']} loss={row['mean_degradation']:+.4f} "
            f"recovery={row['mean_recovery_three_denoisers']:+.4f} "
            f"joint={row['joint_positive_subjects']}/20"
            for row in rows))


if __name__ == "__main__":
    main()
