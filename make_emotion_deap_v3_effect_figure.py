#!/usr/bin/env python3
"""Truthful, provisional DEAP v3 subject-level confirmation figure."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
LABELS = ("V / TSception", "A / TSception", "V / DeepConvNet", "A / DeepConvNet")
COLORS = {"V": "#0072B2", "A": "#D55E00"}
MARKERS = {"TS": "o", "DC": "s"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(payload: dict) -> list[dict]:
    if (payload.get("amendment_id") != "emotion_deap_v3_final_confirmation_20260926"
            or payload.get("confirmation") is not True
            or payload.get("independent_unit") != "subject"
            or len(payload.get("subjects", [])) != 20
            or payload.get("passed_families") != 1
            or payload.get("task_level_confirmation_pass") is not False):
        raise RuntimeError("unexpected frozen DEAP v3 source provenance or gate")
    rows = []
    for family in FAMILIES:
        item = payload["families"][family]
        subjects = item["subject_rows"]
        if set(map(int, subjects)) != set(payload["subjects"]) or item["n_subjects"] != 20:
            raise RuntimeError(f"DEAP subject coverage mismatch: {family}")
        for key, mean in (("clean", item["mean_clean"]),
                          ("degradation", item["mean_degradation"]),
                          ("recovery", item["mean_recovery"])):
            calculated = float(np.mean([subject[key] for subject in subjects.values()]))
            if not np.isclose(calculated, mean, rtol=0, atol=1e-12):
                raise RuntimeError(f"DEAP {family} {key} arithmetic mismatch")
        for key, ci_key, value_key in (("degradation", "degradation_ci95", "mean_degradation"),
                                       ("recovery", "recovery_ci95", "mean_recovery")):
            low, high = item[ci_key]
            if not (low <= item[value_key] <= high):
                raise RuntimeError(f"DEAP {family} {key} CI does not contain estimate")
        rows.append({"family": family, "endpoint": item["endpoint"],
                     "decoder": item["decoder"], "n_subjects": item["n_subjects"],
                     "mean_clean": item["mean_clean"],
                     "mean_degradation": item["mean_degradation"],
                     "degradation_ci95_low": item["degradation_ci95"][0],
                     "degradation_ci95_high": item["degradation_ci95"][1],
                     "mean_recovery": item["mean_recovery"],
                     "recovery_ci95_low": item["recovery_ci95"][0],
                     "recovery_ci95_high": item["recovery_ci95"][1],
                     "positive_subjects": item["positive_subjects"],
                     "confirmation_pass": item["confirmation_pass"],
                     "subject_rows": subjects})
    if [row["confirmation_pass"] for row in rows] != [True, False, False, False]:
        raise RuntimeError("DEAP strict family pass pattern changed")
    # Macro-F1 itself must be bounded. Effect-axis limits are computed below
    # from *all* subject dots and CI endpoints to avoid silent clipping.
    clean_values = [subject["clean"] for row in rows
                    for subject in row["subject_rows"].values()]
    if min(clean_values) < 0 or max(clean_values) > 1:
        raise RuntimeError("clean macro-F1 outside [0, 1]")
    return rows


def write_tables(rows: list[dict], directory: Path, force: bool) -> None:
    summary_path = directory / "family_summary.csv"
    subjects_path = directory / "subject_effects.csv"
    for path in (summary_path, subjects_path):
        if path.exists() and not force:
            raise FileExistsError(f"refusing to overwrite derived table: {path}")
    summary_fields = ["family", "endpoint", "decoder", "n_subjects", "mean_clean",
                      "mean_degradation", "degradation_ci95_low", "degradation_ci95_high",
                      "mean_recovery", "recovery_ci95_low", "recovery_ci95_high",
                      "positive_subjects", "confirmation_pass"]
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in summary_fields} for row in rows)
    with subjects_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle,
                                fieldnames=["family", "subject", "clean", "degradation", "recovery"])
        writer.writeheader()
        for row in rows:
            for subject_id in sorted(row["subject_rows"], key=int):
                subject = row["subject_rows"][subject_id]
                writer.writerow({"family": row["family"], "subject": int(subject_id),
                                 "clean": subject["clean"],
                                 "degradation": subject["degradation"],
                                 "recovery": subject["recovery"]})


def draw(rows: list[dict]):
    effect_values = [subject[key] for row in rows
                     for subject in row["subject_rows"].values()
                     for key in ("degradation", "recovery")]
    effect_values.extend(row[f"{key}_ci95_{end}"] for row in rows
                         for key in ("degradation", "recovery")
                         for end in ("low", "high"))
    boundary_step = 0.05
    tick_step = 0.10
    effect_low = math.floor((min(effect_values) - 0.01) / boundary_step) * boundary_step
    effect_high = math.ceil((max(effect_values) + 0.01) / boundary_step) * boundary_step
    effect_ticks = np.arange(math.ceil(effect_low / tick_step),
                             math.floor(effect_high / tick_step) + 1) * tick_step
    with mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 8,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none",
    }):
        fig, axes = plt.subplots(
            1, 4, figsize=(190 / 25.4, 91 / 25.4), sharey=True,
            gridspec_kw={"width_ratios": [1.18, 1.45, 1.45, 0.48]},
            layout="constrained")
        clean_ax, drop_ax, recovery_ax, gate_ax = axes
        y_positions = np.arange(4)[::-1]
        rng = np.random.default_rng(20260927)
        for index, row in enumerate(rows):
            y = y_positions[index]
            color = COLORS[row["endpoint"]]
            marker = MARKERS[row["family"].split("_")[1]]
            subjects = row["subject_rows"]
            ids = sorted(subjects, key=int)
            offsets = rng.uniform(-0.105, 0.105, size=len(ids))
            for axis, key in ((clean_ax, "clean"),
                              (drop_ax, "degradation"),
                              (recovery_ax, "recovery")):
                values = [subjects[sid][key] for sid in ids]
                axis.scatter(values, y + offsets, s=9, c="#686868",
                             marker=".", alpha=0.75, linewidths=0, zorder=2)
            clean_ax.plot(row["mean_clean"], y, marker=marker,
                          markersize=6.1, color=color, markeredgecolor="black",
                          markeredgewidth=0.45, linestyle="none", zorder=5)
            for axis, metric in ((drop_ax, "degradation"),
                                 (recovery_ax, "recovery")):
                mean = row[f"mean_{metric}"]
                low = row[f"{metric}_ci95_low"]
                high = row[f"{metric}_ci95_high"]
                axis.errorbar(mean, y, xerr=[[mean - low], [high - mean]],
                              fmt=marker, markersize=6.1, color=color,
                              markeredgecolor="black", markeredgewidth=0.45,
                              elinewidth=1.15, capsize=2.3, capthick=1.05,
                              linestyle="none", zorder=5)
            gate_ax.text(0.5, y, "PASS" if row["confirmation_pass"] else "FAIL",
                         ha="center", va="center", fontsize=8,
                         weight="bold" if row["confirmation_pass"] else "normal",
                         color="#111111" if row["confirmation_pass"] else "#555555")
        clean_ax.axvline(0.55, color="#404040", linestyle="--", linewidth=0.9, zorder=1)
        drop_ax.axvline(0, color="#404040", linewidth=0.8, zorder=1)
        drop_ax.axvline(0.03, color="#404040", linestyle="--", linewidth=0.9, zorder=1)
        recovery_ax.axvline(0, color="#404040", linewidth=0.8, zorder=1)
        recovery_ax.axvline(0.015, color="#404040", linestyle="--", linewidth=0.9, zorder=1)
        clean_ax.set(title="(a) Clean decoder", xlabel="Macro-F1")
        drop_ax.set(title="(b) Noise-induced loss", xlabel="Clean − noisy (macro-F1)")
        recovery_ax.set(title="(c) Denoising recovery", xlabel="Processed − noisy (macro-F1)")
        gate_ax.set(title="(d) Gate")
        clean_ax.set_xlim(0, 1)
        clean_ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        for axis in (drop_ax, recovery_ax):
            axis.set_xlim(effect_low, effect_high)
            axis.set_xticks(effect_ticks)
        clean_ax.set_yticks(y_positions, LABELS)
        clean_ax.set_ylim(-0.58, 3.58)
        for axis in (drop_ax, recovery_ax):
            axis.tick_params(axis="y", left=False, labelleft=False)
        gate_ax.set_xlim(0, 1)
        gate_ax.set_xticks([])
        gate_ax.tick_params(axis="y", left=False, labelleft=False)
        for spine in gate_ax.spines.values():
            spine.set_visible(False)
        for axis in (clean_ax, drop_ax, recovery_ax):
            axis.grid(axis="x", color="#E2E2E2", linewidth=0.5, zorder=0)
        return fig


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    source = args.summary.resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    rows = validate(payload)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir / "fig_deap_v3_effects"
    expected = [base.with_suffix(".png"), base.with_suffix(".svg"),
                base.with_suffix(".pdf"),
                args.output_dir / "family_summary.csv", args.output_dir / "subject_effects.csv",
                args.output_dir / "fig_deap_v3_effects.export.json"]
    if not args.force and any(path.exists() for path in expected):
        raise FileExistsError("figure output already exists; pass --force only after review")
    write_tables(rows, args.output_dir, args.force)
    fig = draw(rows)
    skill_scripts = Path("C:/Users/Administrator/.codex/skills/scientific-visualization/scripts")
    sys.path.insert(0, str(skill_scripts))
    from figure_export import export_figure
    try:
        report = export_figure(
            fig, base, formats=["pdf", "svg", "png"], dpi=600,
            bbox_inches=None, facecolor="white", transparent=False,
            overwrite=args.force, write_manifest=True,
            provenance={
                "purpose": "provisional general manuscript candidate; target journal and submission phase unverified",
                "raw_data": str(source), "raw_data_sha256": sha256(source),
                "transformations": ["subject-level raw point display",
                                    "family subject mean from frozen source",
                                    "source-reported 95% subject-bootstrap effect intervals",
                                    "seeded visual y-jitter only (20260927)"],
                "uncertainty": "degradation/recovery: source-reported descriptive 95% subject bootstrap CI (20,000 resamples); clean: subject points and mean without interval",
                "independent_unit": "participant (n=20 per family)",
                "missing_data": "none; every frozen confirmation participant included",
                "gate_note": "dashed lines mark mean components only; strict family gate also requires interval, Holm-adjusted test, positive-subject and denoiser criteria",
                "script": str(Path(__file__).resolve()),
                "script_sha256": sha256(Path(__file__).resolve()),
            },
        )
    finally:
        plt.close(fig)
    print(json.dumps({"source_sha256": sha256(source),
                      "outputs": report["outputs"],
                      "manifest": report.get("manifest")}, indent=2))


if __name__ == "__main__":
    main()
