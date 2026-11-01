#!/usr/bin/env python3
"""Source-audited descriptive DEAP v3 denoiser x artifact supplement."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
LABELS = {"V_TS": "V / TSception", "A_TS": "A / TSception",
          "V_DC": "V / DeepConvNet", "A_DC": "A / DeepConvNet"}
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 5.0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_and_audit(summary_path: Path, manifest_root: Path, audit_path: Path):
    frozen = json.loads(summary_path.read_text(encoding="utf-8"))
    posthoc = json.loads(audit_path.read_text(encoding="utf-8"))
    require(frozen.get("amendment_id") == "emotion_deap_v3_final_confirmation_20260926"
            and frozen.get("confirmation") is True
            and frozen.get("independent_unit") == "subject"
            and len(frozen.get("subjects", [])) == 20
            and frozen.get("passed_families") == 1
            and frozen.get("task_level_confirmation_pass") is False,
            "unexpected frozen confirmation provenance/gate")
    subjects = sorted(frozen["subjects"])
    require(posthoc.get("n_subjects") == 20, "post-hoc audit subject count mismatch")
    paths = [manifest_root / f"sub{subject:02d}.json" for subject in subjects]
    require(set(manifest_root.glob("sub*.json")) == set(paths),
            "manifest inventory differs from 20 frozen subjects")
    observations = []
    for subject, path in zip(subjects, paths):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        require(manifest.get("status") == "complete"
                and manifest.get("confirmation") is True
                and manifest.get("subject") == subject
                and len(manifest.get("cells", {})) == 36,
                f"invalid confirmation manifest: {path}")
        actual = set()
        clean = {}
        for family in FAMILIES:
            value = manifest["clean"][family]
            require(value["n_trials"] == 40 and value["n_segments"] == 600,
                    f"invalid clean trial geometry: {family}/{subject}")
            clean[family] = float(value["macro_f1"])
            old = frozen["families"][family]["subject_rows"][str(subject)]
            require(np.isclose(clean[family], old["clean"], rtol=0, atol=1e-12),
                    f"frozen clean mismatch: {family}/{subject}")
        noisy_by_condition = {}
        for cell in manifest["cells"].values():
            denoiser = cell["denoiser"]
            artifact = cell["noise"]
            snr = float(cell["snr_db"])
            key = (denoiser, artifact, snr)
            require(denoiser in DENOISERS and artifact in ARTIFACTS and snr in SNRS
                    and key not in actual, f"unexpected/duplicate cell: {subject}/{key}")
            actual.add(key)
            for family in FAMILIES:
                noisy = cell["noisy"][family]
                processed = cell["processed"][family]
                require(noisy["n_trials"] == processed["n_trials"] == 40
                        and noisy["n_segments"] == processed["n_segments"] == 600,
                        f"invalid condition trial geometry: {family}/{subject}/{key}")
                noisy_f1 = float(noisy["macro_f1"])
                processed_f1 = float(processed["macro_f1"])
                noisy_key = (family, artifact, snr)
                if noisy_key in noisy_by_condition:
                    require(np.isclose(noisy_f1, noisy_by_condition[noisy_key],
                                       rtol=0, atol=1e-12),
                            f"noisy comparator differs across denoisers: {subject}/{noisy_key}")
                noisy_by_condition[noisy_key] = noisy_f1
                observations.append({
                    "subject": subject, "family": family,
                    "denoiser": denoiser, "artifact": artifact,
                    "snr_db": snr, "alpha": float(cell["alpha"]),
                    "clean_macro_f1": clean[family],
                    "noisy_macro_f1": noisy_f1,
                    "processed_macro_f1": processed_f1,
                    "degradation": clean[family] - noisy_f1,
                    "recovery": processed_f1 - noisy_f1,
                })
        require(actual == {(d, a, s) for d in DENOISERS for a in ARTIFACTS for s in SNRS},
                f"incomplete 3x4x3 condition grid: {subject}")
        for family in FAMILIES:
            rows = [row for row in observations
                    if row["subject"] == subject and row["family"] == family]
            previous = frozen["families"][family]["subject_rows"][str(subject)]
            require(len(rows) == 36
                    and np.isclose(np.mean([row["degradation"] for row in rows]),
                                   previous["degradation"], rtol=0, atol=1e-12)
                    and np.isclose(np.mean([row["recovery"] for row in rows]),
                                   previous["recovery"], rtol=0, atol=1e-12),
                    f"frozen effect mismatch: {family}/{subject}")
    require(len(observations) == 20 * 4 * 3 * 4 * 3,
            "unexpected full-grid observation count")
    grouped = defaultdict(lambda: defaultdict(list))
    for row in observations:
        grouped[(row["family"], row["denoiser"], row["artifact"])][row["subject"]].append(row)
    display_rows = []
    for family in FAMILIES:
        for denoiser in DENOISERS:
            for artifact in ARTIFACTS:
                by_subject = grouped[(family, denoiser, artifact)]
                require(set(by_subject) == set(subjects)
                        and all({r["snr_db"] for r in values} == set(SNRS)
                                and len(values) == 3 for values in by_subject.values()),
                        f"subject/SNR coverage mismatch: {family}/{denoiser}/{artifact}")
                recoveries = np.asarray([np.mean([r["recovery"] for r in by_subject[s]])
                                         for s in subjects], dtype=float)
                degradations = np.asarray([np.mean([r["degradation"] for r in by_subject[s]])
                                           for s in subjects], dtype=float)
                label = f"{denoiser}|{artifact}"
                previous = posthoc["families"][family]["by_denoiser_artifact"][label]
                require(np.isclose(recoveries.mean(), previous["mean_recovery"],
                                   rtol=0, atol=1e-12)
                        and int((recoveries > 0).sum()) == previous["positive_subjects"],
                        f"post-hoc crosscheck mismatch: {family}/{label}")
                rng_seed = int(hashlib.sha256(f"{family}/{label}".encode()).hexdigest()[:8], 16)
                rng = np.random.default_rng(rng_seed)
                draws = rng.integers(0, 20, size=(20000, 20))
                ci = np.quantile(recoveries[draws].mean(axis=1), [0.025, 0.975])
                display_rows.append({
                    "family": family, "denoiser": denoiser, "artifact": artifact,
                    "n_subjects": 20, "n_snr_per_subject": 3,
                    "mean_recovery": float(recoveries.mean()),
                    "descriptive_bootstrap_ci95_low": float(ci[0]),
                    "descriptive_bootstrap_ci95_high": float(ci[1]),
                    "positive_subjects": int((recoveries > 0).sum()),
                    "mean_degradation": float(degradations.mean()),
                    "strict_family_confirmation_pass": frozen["families"][family]["confirmation_pass"],
                })
    require([frozen["families"][f]["confirmation_pass"] for f in FAMILIES]
            == [True, False, False, False], "strict family gate pattern changed")
    return frozen, paths, observations, display_rows


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(rows: list[dict]):
    lookup = {(r["family"], r["denoiser"], r["artifact"]): r["mean_recovery"]
              for r in rows}
    matrices = {family: np.asarray([[lookup[(family, d, a)] for a in ARTIFACTS]
                                    for d in DENOISERS]) for family in FAMILIES}
    largest = max(float(np.max(np.abs(matrix))) for matrix in matrices.values())
    limit = max(0.01, math.ceil((largest + 1e-12) * 100) / 100)
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 7.5,
                         "axes.titlesize": 8.2, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "figure.facecolor": "white",
                         "axes.facecolor": "white", "pdf.fonttype": 42,
                         "svg.fonttype": "none"}):
        fig, axes = plt.subplots(2, 2, figsize=(185 / 25.4, 130 / 25.4),
                                 layout="constrained")
        norm = mpl.colors.TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        image = None
        for index, (axis, family) in enumerate(zip(axes.flat, FAMILIES)):
            matrix = matrices[family]
            image = axis.imshow(matrix, cmap="BrBG", norm=norm,
                                interpolation="nearest", aspect="auto")
            for i in range(len(DENOISERS)):
                for j in range(len(ARTIFACTS)):
                    value = matrix[i, j]
                    label = "0.000" if abs(value) < 0.0005 else f"{value:+.3f}"
                    axis.text(j, i, label, ha="center", va="center",
                              fontsize=7, fontweight="medium",
                              color="white" if abs(value) > 0.63 * limit else "#111111")
            status = "PASS" if family == "V_TS" else "FAIL"
            if family == "A_DC":
                status = "FAIL (no anchor)"
            axis.set_title(f"({chr(97 + index)}) {LABELS[family]} — {status}")
            axis.set_xticks(range(len(ARTIFACTS)), ARTIFACTS)
            axis.set_yticks(range(len(DENOISERS)), DENOISERS)
            axis.set_xticks(np.arange(-0.5, 4, 1), minor=True)
            axis.set_yticks(np.arange(-0.5, 3, 1), minor=True)
            axis.grid(which="minor", color="#BDBDBD", linewidth=0.35)
            axis.tick_params(which="minor", bottom=False, left=False)
            axis.tick_params(axis="both", length=0)
        fig.colorbar(image, ax=list(axes.flat), shrink=0.80,
                     label="Mean processed − noisy trial macro-F1")
        fig.suptitle("DEAP v3: descriptive recovery by denoiser and artifact\n"
                     "(20 participants; three SNR levels averaged)", fontsize=9)
        return fig, limit


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--manifests", type=Path, required=True)
    p.add_argument("--failure-audit", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--force", action="store_true",
                   help="replace only this script's exact derived figure/table outputs")
    args = p.parse_args()
    frozen, paths, observations, display_rows = load_and_audit(
        args.summary, args.manifests, args.failure_audit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir / "fig_deap_v3_recovery_heterogeneity"
    output_paths = [args.output_dir / "subject_condition_effects.csv",
                    args.output_dir / "denoiser_artifact_summary.csv",
                    args.output_dir / "README.md", base.with_suffix(".pdf"),
                    base.with_suffix(".svg"), base.with_suffix(".png"),
                    args.output_dir / "fig_deap_v3_recovery_heterogeneity.export.json"]
    if not args.force and any(path.exists() for path in output_paths):
        raise FileExistsError("refusing to overwrite existing supplement; inspect it first")
    write_csv(observations, output_paths[0])
    write_csv(display_rows, output_paths[1])
    fig, limit = draw(display_rows)
    sys.path.insert(0, "C:/Users/Administrator/.codex/skills/scientific-visualization/scripts")
    from figure_export import export_figure
    try:
        exported = export_figure(
            fig, base, formats=["pdf", "svg", "png"], dpi=600,
            bbox_inches=None, facecolor="white", transparent=False,
            overwrite=args.force, write_manifest=True,
            provenance={
                "purpose": "provisional general manuscript supplement; target publisher and submission phase unverified",
                "frozen_summary": str(args.summary.resolve()),
                "frozen_summary_sha256": sha256(args.summary),
                "failure_audit": str(args.failure_audit.resolve()),
                "failure_audit_sha256": sha256(args.failure_audit),
                "confirmation_manifest_sha256": {path.name: sha256(path) for path in paths},
                "script": str(Path(__file__).resolve()),
                "script_sha256": sha256(Path(__file__)),
                "transformation": "within each participant/family/denoiser/artifact average processed-minus-noisy trial macro-F1 over -5, 0, +5 dB; then equal-weight average 20 participant values",
                "uncertainty": "not displayed in heatmap; companion summary CSV contains 20,000-resample descriptive participant-bootstrap 95% intervals per cell, with no multiplicity claim",
                "color_scale": {"cmap": "BrBG", "center": 0,
                                "symmetric_limit": limit, "shared_all_panels": True},
                "missing_data": "none; all 20 x 4 x 3 x 4 x 3 cells verified",
                "confirmation_boundary": "frozen strict gate passes 1/4; A_DC lacks clean/degradation anchor; no new model selection or hypothesis test",
            })
    finally:
        plt.close(fig)
    lines = ["# DEAP v3 recovery heterogeneity — provisional supplement", "",
             "This is a descriptive re-display of the frozen 20-participant independent DEAP confirmation, not a new confirmation, a model-selection screen, or proof that every condition benefits from denoising. The strict four-family composite still passes 1/4; A×DeepConvNet lacks a valid clean/degradation anchor.", "",
             "Each cell is the equal-weight mean across 20 participants of that participant's mean processed-minus-noisy trial macro-F1 over the three fixed SNRs (−5, 0, +5 dB). All 48 denoiser×artifact×family cells use one symmetric color scale centered at zero; signed numbers redundantly encode the values. No cell was hidden or clipped. The full 2,880-row subject×condition source table and 48-row summary with descriptive bootstrap intervals accompany the figure; these intervals are not multiplicity-adjusted inferential tests.", "",
             f"Source frozen summary SHA-256: `{sha256(args.summary)}`. Post-confirmation diagnostic audit SHA-256: `{sha256(args.failure_audit)}`. Every one of the 20 participant manifests was checked for 36 unique conditions, 40-trial geometry, frozen subject-level effects, and the previously reported denoiser×artifact means.", "",
             "Suggested caption: **DEAP confirmation heterogeneity across denoisers and artifact classes.** Four panels show participant-mean processed-minus-noisy trial macro-F1 for EEGDnet, EEGIFNet and SimpleCNN under EOG, EMG, ECG and motion artifacts, averaging the three preregistered SNRs within participant before averaging participants (n=20). Cells share a zero-centered signed scale and print exact rounded effects; full subject values and descriptive uncertainty are supplied separately. The A×DeepConvNet panel is descriptive only because its clean decoder and degradation anchor did not pass the frozen criteria. The original strict four-family confirmation gate remains 1/4.", "",
             "Alt text: Four small heatmaps compare DEAP valence and arousal with TSception and DeepConvNet. Rows are denoisers and columns are artifact types. Numeric cells show signed macro-F1 recovery; brown indicates negative values and teal positive values. Most EOG cells are positive, EMG cells are near zero, and some EEGDnet–DeepConvNet cells are negative. Only the valence–TSception family passed the original strict composite gate; arousal–DeepConvNet lacks a valid clean/degradation anchor.", "",
             "Scientific-visualization procedure adapted from Kassis et al., *Scientific Agent Skills* (2026), https://doi.org/10.48550/arXiv.2609.00065. This workflow attribution does not validate the experimental effect. Final journal format, article type, phase and physical width require author confirmation and live publisher checks before submission.", ""]
    output_paths[2].write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"subject_condition_rows": len(observations),
                      "display_cells": len(display_rows),
                      "strict_passed_families": frozen["passed_families"],
                      "color_limit": limit,
                      "outputs": exported["outputs"]}, indent=2))


if __name__ == "__main__":
    main()
