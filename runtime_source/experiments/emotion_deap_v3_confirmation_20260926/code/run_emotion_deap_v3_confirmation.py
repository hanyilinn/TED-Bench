#!/usr/bin/env python3
"""Frozen 20-subject confirmation for DEAP task-oriented denoising."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon


MASTER_SEED = 20260926
SUBJECTS = (2, 3, 4, 6, 7, 8, 10, 11, 12, 15,
            18, 19, 20, 22, 23, 24, 26, 27, 28, 31)
NOISES = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 5.0)
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
FAMILIES = {
    "V_TS": ("V", "TSception", "replace50"),
    "A_TS": ("A", "TSception", "replace50"),
    "V_DC": ("V", "DeepConvNet", "concat50"),
    "A_DC": ("A", "DeepConvNet", "replace50"),
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def eval_path(root: Path, subject: int) -> Path:
    return root / "eval_manifests" / f"sub{subject:02d}.json"


def load_alphas(path: Path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    alpha = obj["alpha_by_denoiser_noise"]
    expected = {f"{den}|{noise}" for den in DENOISERS for noise in NOISES}
    if set(alpha) != expected:
        raise RuntimeError("locked alpha table is incomplete")
    return {key: float(value) for key, value in alpha.items()}


def evaluate_subject(base, mix, gate, args, subject: int,
                     device: torch.device):
    project_root = args.experiment_root.parents[1]
    sys.path.insert(0, str(project_root))
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    import denoisers.inference_finetuned as ft_inference

    ft_inference._FINETUNED_DIR = args.finetuned_root
    ft_inference.clear_ft_cache()
    locked_alpha = load_alphas(args.alpha_summary)
    raw_v, labels_v = base.load_subject(args.source_root, "V", subject)
    raw_a, labels_a = base.load_subject(args.source_root, "A", subject)
    if not np.array_equal(raw_v[..., :16], raw_a[..., :16]):
        raise RuntimeError("V/A waveform copies differ")
    labels = {"V": labels_v, "A": labels_a}
    raw_cont = base.segments_to_continuous(raw_v)
    clean = base.clean_filter(raw_v)
    clean_cont = base.segments_to_continuous(clean)
    bundles = {
        family: gate.load_bundle(
            base, mix, args.source_root, args.experiment_root,
            family, subject, device)
        for family in FAMILIES
    }

    def metrics(segments):
        return {
            family: base.evaluate_bundle(
                bundles[family], segments, labels[FAMILIES[family][0]], device)
            for family in FAMILIES
        }

    path = eval_path(args.experiment_root, subject)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "status": "running", "subject": subject, "confirmation": True,
            "task_name": args.task_name, "locked_alpha": locked_alpha,
            "clean": metrics(clean), "cells": {},
        }
        base.atomic_json(path, manifest)
    injector = NoiseInjectorV2(
        sfreq=128.0,
        seed=base.stable_seed(MASTER_SEED, "v2_test_injector", subject),
        artifact_partition="test", split_seed=1,
        channel_names=list(base.CHANNELS))
    for noise in NOISES:
        injected = injector.inject_dB(
            raw_cont, noise, snr_db=list(SNRS),
            seed=base.stable_seed(MASTER_SEED, subject, noise))
        if not np.allclose(injected["clean"][:40], clean_cont,
                           rtol=2e-5, atol=2e-5):
            raise RuntimeError(f"test injector clean mismatch {noise}")
        for snr_index, snr in enumerate(SNRS):
            noisy = injected["noisy"][snr_index * 40:(snr_index + 1) * 40]
            noisy_metrics = metrics(base.continuous_to_segments(noisy))
            for denoiser in DENOISERS:
                key = f"{denoiser}|{noise}|{snr:g}"
                if key in manifest["cells"]:
                    print(f"[confirm] skip sub{subject}/{key}", flush=True)
                    continue
                restored = denoise_overlap_add(
                    noisy, denoiser, noise, task_name=args.task_name,
                    use_finetuned=True, device=str(device), window_size=512,
                    hop_size=256, trial_batch_size=8, window_batch=2048)
                alpha = locked_alpha[f"{denoiser}|{noise}"]
                processed = noisy + np.float32(alpha) * (restored - noisy)
                manifest["cells"][key] = {
                    "denoiser": denoiser, "noise": noise, "snr_db": snr,
                    "alpha": alpha, "noisy": noisy_metrics,
                    "processed": metrics(base.continuous_to_segments(processed)),
                }
                base.atomic_json(path, manifest)
                print(f"[confirm] sub{subject}/{key}", flush=True)
        del injected
        ft_inference.clear_ft_cache()
        gc.collect()
        torch.cuda.empty_cache()
    manifest["status"] = "complete"
    base.atomic_json(path, manifest)
    print(f"[confirm] COMPLETE sub{subject}", flush=True)


def avg(values):
    return float(np.mean(list(values)))


def bootstrap_ci(values, seed: int, n: int = 20000):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(draws, [0.025, 0.975])]


def signed_rank(values):
    values = np.asarray(values, dtype=np.float64)
    if np.allclose(values, 0):
        return 1.0
    return float(wilcoxon(values, alternative="two-sided",
                          zero_method="wilcox").pvalue)


def holm(pvalues):
    ordered = sorted(pvalues, key=pvalues.get)
    out, running = {}, 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * pvalues[key]))
        out[key] = running
    return out


def analyze(base, root: Path, subjects, alpha_summary: Path):
    manifests = []
    for subject in subjects:
        obj = json.loads(eval_path(root, subject).read_text(encoding="utf-8"))
        if obj.get("status") != "complete":
            raise RuntimeError(f"incomplete subject {subject}")
        manifests.append(obj)
    families, raw_p = {}, {}
    for family, (endpoint, decoder, mode) in FAMILIES.items():
        subject_rows = {}
        den_pool = {den: [] for den in DENOISERS}
        for manifest in manifests:
            clean = manifest["clean"][family]["macro_f1"]
            degradation, recovery = [], []
            per_den = {den: [] for den in DENOISERS}
            for cell in manifest["cells"].values():
                noisy = cell["noisy"][family]["macro_f1"]
                processed = cell["processed"][family]["macro_f1"]
                degradation.append(clean - noisy)
                recovery.append(processed - noisy)
                per_den[cell["denoiser"]].append(processed - noisy)
            den_values = {den: avg(vals) for den, vals in per_den.items()}
            for den, value in den_values.items():
                den_pool[den].append(value)
            subject_rows[str(manifest["subject"])] = {
                "clean": clean, "degradation": avg(degradation),
                "recovery": avg(recovery), "denoiser_recovery": den_values,
            }
        d = [row["degradation"] for row in subject_rows.values()]
        r = [row["recovery"] for row in subject_rows.values()]
        den_recovery = {den: avg(vals) for den, vals in den_pool.items()}
        raw_p[family] = signed_rank(r)
        families[family] = {
            "endpoint": endpoint, "decoder": decoder, "training_mode": mode,
            "mean_clean": avg(row["clean"] for row in subject_rows.values()),
            "mean_degradation": avg(d),
            "degradation_ci95": bootstrap_ci(
                d, base.stable_seed(MASTER_SEED, family, "degradation")),
            "degradation_wilcoxon_p": signed_rank(d),
            "mean_recovery": avg(r),
            "recovery_ci95": bootstrap_ci(
                r, base.stable_seed(MASTER_SEED, family, "recovery")),
            "recovery_wilcoxon_p_raw": raw_p[family],
            "positive_subjects": sum(v > 0 for v in r),
            "n_subjects": len(r),
            "positive_denoisers": sum(v > 0 for v in den_recovery.values()),
            "denoiser_recovery": den_recovery,
            "subject_rows": subject_rows,
        }
    adjusted = holm(raw_p)
    for family, row in families.items():
        row["recovery_wilcoxon_p_holm"] = adjusted[family]
        row["confirmation_pass"] = bool(
            row["mean_clean"] >= 0.55 and
            row["mean_degradation"] >= 0.03 and row["degradation_ci95"][0] > 0 and
            row["mean_recovery"] >= 0.015 and row["recovery_ci95"][0] > 0 and
            row["recovery_wilcoxon_p_holm"] < 0.05 and
            row["positive_subjects"] >= 15 and row["positive_denoisers"] >= 2)
    passed = [row for row in families.values() if row["confirmation_pass"]]
    task_pass = bool(
        len(passed) >= 3 and
        {row["endpoint"] for row in passed} == {"V", "A"} and
        {row["decoder"] for row in passed} == {"TSception", "DeepConvNet"})
    payload = {
        "amendment_id": "emotion_deap_v3_final_confirmation_20260926",
        "confirmation": True, "subjects": list(subjects),
        "independent_unit": "subject", "bootstrap_resamples": 20000,
        "alpha_by_denoiser_noise_locked": load_alphas(alpha_summary),
        "families": families, "passed_families": len(passed),
        "task_level_confirmation_pass": task_pass,
    }
    out = root / "analysis_confirmation"
    out.mkdir(parents=True, exist_ok=True)
    base.atomic_json(out / "summary.json", payload)
    lines = [
        "# DEAP v3 frozen 20-subject confirmation", "",
        "Independent unit: subject; all training settings and residual strengths were frozen before accessing these subjects.", "",
        "| Family | Clean | Degradation [95% CI] | Recovery [95% CI] | Holm p | Positive subjects | Positive denoisers | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for family in FAMILIES:
        row = families[family]
        dci, rci = row["degradation_ci95"], row["recovery_ci95"]
        lines.append(
            f"| {row['endpoint']}|{row['decoder']} | {row['mean_clean']:.4f} | "
            f"{row['mean_degradation']:.4f} [{dci[0]:.4f}, {dci[1]:.4f}] | "
            f"{row['mean_recovery']:.4f} [{rci[0]:.4f}, {rci[1]:.4f}] | "
            f"{row['recovery_wilcoxon_p_holm']:.4g} | "
            f"{row['positive_subjects']}/{row['n_subjects']} | "
            f"{row['positive_denoisers']}/3 | "
            f"{'PASS' if row['confirmation_pass'] else 'FAIL'} |")
    lines.extend(["", f"Task-level confirmation: {'PASS' if task_pass else 'FAIL'}", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("train", "evaluate", "analyze"), required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--experiment-root", type=Path, required=True)
    p.add_argument("--base-code", type=Path, required=True)
    p.add_argument("--mix-code", type=Path, required=True)
    p.add_argument("--gate-code", type=Path, required=True)
    p.add_argument("--alpha-summary", type=Path, required=True)
    p.add_argument("--finetuned-root", type=Path, required=True)
    p.add_argument("--task-name", default="final12")
    p.add_argument("--family", choices=tuple(FAMILIES))
    p.add_argument("--subjects", type=int, nargs="+", default=list(SUBJECTS))
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    base = load_module("deap_v1_base", args.base_code)
    mix = load_module("deap_mix_base", args.mix_code)
    gate = load_module("deap_gate_base", args.gate_code)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.stage == "train":
        if args.family is None:
            raise SystemExit("--family is required for train")
        for subject in args.subjects:
            gate.train_subject(base, mix, args.source_root, args.experiment_root,
                               args.family, subject, device)
    elif args.stage == "evaluate":
        for subject in args.subjects:
            evaluate_subject(base, mix, gate, args, subject, device)
    else:
        analyze(base, args.experiment_root, args.subjects, args.alpha_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
