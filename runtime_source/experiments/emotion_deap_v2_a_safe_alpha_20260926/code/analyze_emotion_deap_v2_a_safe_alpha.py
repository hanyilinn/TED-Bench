#!/usr/bin/env python3
"""Prelocked development analysis for A|DeepConvNet denoiser-safe alpha."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


SUBJECTS = (0, 14, 16, 30)
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


def load_base(path: Path):
    spec = importlib.util.spec_from_file_location("deap_v1_base", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def avg(values):
    return float(np.mean(list(values)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--v2-root", type=Path, required=True)
    p.add_argument("--mix-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--base-code", type=Path, required=True)
    args = p.parse_args()
    base = load_base(args.base_code)

    manifests = {}
    for subject in SUBJECTS:
        path = (args.v2_root / "eval_alpha_manifests" / "noise_augmented" /
                "shared" / f"sub{subject:02d}.json")
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj.get("status") != "complete":
            raise RuntimeError(f"incomplete alpha manifest {path}")
        manifests[subject] = obj

    screens, selected = {}, {}
    for denoiser in DENOISERS:
        candidates = []
        for alpha in ALPHAS:
            subject_values = {}
            for subject, manifest in manifests.items():
                values = []
                for cell in manifest["cells"].values():
                    if cell["denoiser"] != denoiser:
                        continue
                    noisy = cell["noisy"]["A"]["DeepConvNet"]["macro_f1"]
                    processed = cell["alpha_metrics"][f"{alpha:g}"]["A"]["DeepConvNet"]["macro_f1"]
                    values.append(processed - noisy)
                subject_values[str(subject)] = avg(values)
            nonnegative = sum(value >= 0 for value in subject_values.values())
            candidates.append({
                "alpha": alpha, "mean_recovery": avg(subject_values.values()),
                "nonnegative_subjects": nonnegative,
                "strictly_positive_subjects": sum(
                    value > 0 for value in subject_values.values()),
                "subject_values": subject_values,
                "eligible": nonnegative >= 3,
            })
        eligible = [row for row in candidates if row["eligible"]]
        chosen = max(eligible, key=lambda row: (row["mean_recovery"], -row["alpha"]))
        screens[denoiser] = candidates
        selected[denoiser] = chosen["alpha"]

    subject_rows = {}
    denoiser_values = {den: [] for den in DENOISERS}
    for subject, manifest in manifests.items():
        clean = manifest["clean"]["A"]["DeepConvNet"]["macro_f1"]
        degradation, recovery = [], []
        per_denoiser = {den: [] for den in DENOISERS}
        for cell in manifest["cells"].values():
            denoiser = cell["denoiser"]
            alpha = selected[denoiser]
            noisy = cell["noisy"]["A"]["DeepConvNet"]["macro_f1"]
            processed = cell["alpha_metrics"][f"{alpha:g}"]["A"]["DeepConvNet"]["macro_f1"]
            degradation.append(clean - noisy)
            recovery.append(processed - noisy)
            per_denoiser[denoiser].append(processed - noisy)
        den_values = {den: avg(vals) for den, vals in per_denoiser.items()}
        for den, value in den_values.items():
            denoiser_values[den].append(value)
        subject_rows[str(subject)] = {
            "clean": clean, "degradation": avg(degradation),
            "recovery": avg(recovery), "denoiser_recovery": den_values,
        }
    denoiser_recovery = {
        den: avg(values) for den, values in denoiser_values.items()}
    family = {
        "endpoint": "A", "decoder": "DeepConvNet",
        "mean_clean": avg(row["clean"] for row in subject_rows.values()),
        "mean_degradation": avg(
            row["degradation"] for row in subject_rows.values()),
        "mean_recovery": avg(row["recovery"] for row in subject_rows.values()),
        "positive_subjects": sum(
            row["recovery"] > 0 for row in subject_rows.values()),
        "n_subjects": len(subject_rows),
        "positive_denoisers": sum(value > 0 for value in denoiser_recovery.values()),
        "denoiser_recovery": denoiser_recovery,
        "subject_rows": subject_rows,
    }
    family["development_gate_pass"] = bool(
        family["mean_clean"] >= 0.55 and family["mean_degradation"] >= 0.03 and
        family["mean_recovery"] >= 0.015 and family["positive_subjects"] >= 3 and
        family["positive_denoisers"] >= 2)

    v2 = json.loads((args.v2_root / "analysis_dev_alpha" / "summary.json").read_text(
        encoding="utf-8"))
    mix = json.loads((args.mix_root / "analysis_dev" / "summary.json").read_text(
        encoding="utf-8"))
    frozen = {
        "V|TSception": v2["protocols"]["noise_augmented"]["families"]["V|TSception"],
        "A|TSception": v2["protocols"]["noise_augmented"]["families"]["A|TSception"],
        "V|DeepConvNet": mix["arms"]["concat50"]["V"],
    }
    task_pass = bool(family["development_gate_pass"] and all(
        row["development_gate_pass"] for row in frozen.values()))
    payload = {
        "amendment_id": "emotion_deap_v2_deepconv_a_safe_alpha_20260926",
        "development_only": True, "subjects": list(SUBJECTS),
        "selection_rule": "one subject-safe alpha per denoiser, shared across artifacts and SNRs for A|DeepConvNet",
        "alpha_screens": screens, "selected_alpha_by_denoiser": selected,
        "target_family": family, "frozen_passing_families": frozen,
        "combined_task_development_gate_pass": task_pass,
        "method_gate_enabled": task_pass,
    }
    out = args.out_root / "analysis_dev"
    out.mkdir(parents=True, exist_ok=True)
    base.atomic_json(out / "summary.json", payload)
    lines = [
        "# DEAP v2 A|DeepConvNet subject-safe residual calibration", "",
        "Development subjects only; no held-out subjects were accessed.", "",
        "Selected alpha by denoiser: " + ", ".join(
            f"{den}={selected[den]:g}" for den in DENOISERS), "",
        "| Family | Clean | Degradation | Recovery | Positive subjects | Positive denoisers | Pass |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for key, row in frozen.items():
        lines.append(
            f"| {key} | {row['mean_clean']:.4f} | {row['mean_degradation']:.4f} | "
            f"{row['mean_recovery']:.4f} | {row['positive_subjects']}/{row['n_subjects']} | "
            f"{row['positive_denoisers']}/3 | PASS |")
    lines.append(
        f"| A|DeepConvNet | {family['mean_clean']:.4f} | "
        f"{family['mean_degradation']:.4f} | {family['mean_recovery']:.4f} | "
        f"{family['positive_subjects']}/{family['n_subjects']} | "
        f"{family['positive_denoisers']}/3 | "
        f"{'PASS' if family['development_gate_pass'] else 'FAIL'} |")
    lines.extend(["", f"Combined task development gate: {'PASS' if task_pass else 'FAIL'}", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
