#!/usr/bin/env python3
"""Exploratory two-denoiser DEAP extension; frozen v3 results stay untouched."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
CONFIRM = PROJECT / "experiments" / "emotion_deap_v3_confirmation_20260926"
SOURCE = Path("/data2/ylhan2025/10_TSception-main/train_decode")
BASE = (PROJECT / "experiments" / "emotion_deap_v1_20260926" /
        "code" / "run_emotion_deap_v1.py")
MIX = (PROJECT / "experiments" / "emotion_deap_v2_deepconv_mix_20260926" /
       "code" / "run_emotion_deap_v2_deepconv_mix.py")
GATE = (PROJECT / "experiments" / "emotion_deap_v2_method_gate_20260926" /
        "code" / "run_emotion_deap_v2_method_gate.py")
MODELS = ("ResCNN", "CT_DCENet")
SUBJECTS = (2, 3, 4, 6, 7, 8, 10, 11, 12, 15,
            18, 19, 20, 22, 23, 24, 26, 27, 28, 31)
sys.path.insert(0, str(CONFIRM / "code"))
sys.path.insert(0, str(PROJECT))
import run_emotion_deap_v3_confirmation as core  # noqa: E402


def target(subject: int) -> Path:
    return EXPERIMENT / "eval_manifests" / f"sub{subject:02d}.json"


def evaluate(subject: int, device: str):
    original = CONFIRM / "eval_manifests" / f"sub{subject:02d}.json"
    frozen = json.loads(original.read_text(encoding="utf-8"))
    if frozen.get("status") != "complete":
        raise RuntimeError(f"frozen v3 subject incomplete: {subject}")
    path = target(subject)
    if not path.exists():
        payload = {
            "status": "running", "subject": subject,
            "confirmation": False, "exploratory": True,
            "source_v3_manifest": str(original),
            "task_name": "final12",
            "locked_alpha": {f"{m}|{n}": 1.0 for m in MODELS
                             for n in core.NOISES},
            "clean": frozen["clean"], "cells": {},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    core.DENOISERS = MODELS
    core.eval_path = lambda _root, s: target(s)
    # The frozen runner used 2048 denoiser windows per forward pass. The
    # larger CT-DCENet must use a smaller inference batch on shared 10-GB GPUs.
    import utils.denoising_windows as windows
    original_denoise = windows.denoise_overlap_add

    def bounded_denoise(*args, **kwargs):
        model_name = args[1] if len(args) > 1 else kwargs.get("model_name")
        kwargs["window_batch"] = 16 if model_name == "CT_DCENet" else 128
        return original_denoise(*args, **kwargs)

    windows.denoise_overlap_add = bounded_denoise
    args = argparse.Namespace(
        source_root=SOURCE, experiment_root=CONFIRM,
        finetuned_root=EXPERIMENT / "checkpoints",
        alpha_summary=EXPERIMENT / "alpha_fixed.json",
        task_name="final12")
    base = core.load_module("deap_ext_base", BASE)
    mix = core.load_module("deap_ext_mix", MIX)
    gate = core.load_module("deap_ext_gate", GATE)
    core.evaluate_subject(base, mix, gate, args, subject,
                          torch.device(device if torch.cuda.is_available()
                                       else "cpu"))


def analyze():
    manifests = [json.loads(target(s).read_text(encoding="utf-8"))
                 for s in SUBJECTS]
    if any(m.get("status") != "complete" for m in manifests):
        raise RuntimeError("all 20 exploratory subject evaluations required")
    rows = []
    for family in core.FAMILIES:
        for model in MODELS:
            subject_rows = []
            for manifest in manifests:
                cells = [c for c in manifest["cells"].values()
                         if c["denoiser"] == model]
                if len(cells) != 12:
                    raise RuntimeError(f"missing cells: {manifest['subject']} "
                                       f"{family} {model}: {len(cells)}")
                clean = manifest["clean"][family]["macro_f1"]
                degradation = float(np.mean([
                    clean - c["noisy"][family]["macro_f1"] for c in cells]))
                recovery = float(np.mean([
                    c["processed"][family]["macro_f1"] -
                    c["noisy"][family]["macro_f1"] for c in cells]))
                subject_rows.append({
                    "subject": manifest["subject"], "clean": clean,
                    "degradation": degradation, "recovery": recovery})
            d = np.array([r["degradation"] for r in subject_rows])
            r = np.array([v["recovery"] for v in subject_rows])
            seed = 20260927 + 10 * list(core.FAMILIES).index(family) + MODELS.index(model)
            rng = np.random.default_rng(seed)
            draws = rng.choice(r, size=(20000, len(r)), replace=True).mean(axis=1)
            rows.append({
                "family": family, "model": model, "n_subjects": len(r),
                "clean_macro_f1": float(np.mean([v["clean"] for v in subject_rows])),
                "mean_degradation": float(d.mean()),
                "mean_recovery": float(r.mean()),
                "recovery_ci95": [float(x) for x in np.quantile(draws, [.025, .975])],
                "positive_subjects": int(np.sum(r > 0)),
                "subject_rows": subject_rows,
            })
    out = EXPERIMENT / "analysis_exploratory"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({
        "status": "complete", "confirmation": False, "exploratory": True,
        "alpha": 1.0, "n_subjects": 20,
        "models": list(MODELS), "rows": rows,
        "caveat": "All DEAP subjects have been viewed in prior development/confirmation; these new-model results are not an independent confirmation."
    }, indent=2), encoding="utf-8")
    lines = ["# DEAP ResCNN/CT-DCENet exploratory extension", "",
             "The frozen v3 confirmation is unchanged. These models were adapted "
             "at native 128 Hz on the pre-existing 10/2 development subjects; "
             "the 20 previously examined subjects are descriptive, not new independent confirmation.", "",
             "| Family | Model | Clean macro-F1 | Degradation | Recovery [95% bootstrap CI] | Positive subjects |",
             "|---|---|---:|---:|---:|---:|"]
    for row in rows:
        lo, hi = row["recovery_ci95"]
        lines.append(f"| {row['family']} | {row['model']} | "
                     f"{row['clean_macro_f1']:.4f} | {row['mean_degradation']:.4f} | "
                     f"{row['mean_recovery']:.4f} [{lo:.4f}, {hi:.4f}] | "
                     f"{row['positive_subjects']}/20 |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("evaluate", "analyze"), required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=SUBJECTS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "analyze":
        analyze()
    else:
        for subject in args.subjects:
            if subject not in SUBJECTS:
                raise ValueError(f"not in original v3 evaluation partition: {subject}")
            evaluate(subject, args.device)


if __name__ == "__main__":
    main()
