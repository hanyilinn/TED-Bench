#!/usr/bin/env python3
"""Exploratory DEAP transfer screen for the SEED task-preserving denoisers.

Only the 12 already-seen DEAP subjects are used.  Existing subject-wise
decoder checkpoints are reused; the remaining 20 subjects stay unopened.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch


MASTER_SEED = 20260926
DEV4 = (0, 14, 16, 30)
METHOD8 = (1, 5, 9, 13, 17, 21, 25, 29)
SEEN12 = DEV4 + METHOD8
NOISES = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 5.0)
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
FAMILIES = {
    "V_TS": ("V", "TSception"),
    "A_TS": ("A", "TSception"),
    "V_DC": ("V", "DeepConvNet"),
    "A_DC": ("A", "DeepConvNet"),
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def eval_path(root: Path, subject: int) -> Path:
    return root / "eval_manifests" / f"sub{subject:02d}.json"


def load_bundles(base, v2, mix, gate, source_root: Path, roots: dict,
                 subject: int, device: torch.device):
    if subject in METHOD8:
        return {
            family: gate.load_bundle(
                base, mix, source_root, roots["gate"], family, subject, device)
            for family in FAMILIES
        }
    if subject not in DEV4:
        raise ValueError(f"subject {subject} is outside the seen-12 screen")
    bundles = {
        "V_TS": v2.load_bundle(
            base, source_root, roots["v2"], "noise_augmented", None,
            "V", "TSception", subject, device),
        "A_TS": v2.load_bundle(
            base, source_root, roots["v2"], "noise_augmented", None,
            "A", "TSception", subject, device),
        "A_DC": v2.load_bundle(
            base, source_root, roots["v2"], "noise_augmented", None,
            "A", "DeepConvNet", subject, device),
        "V_DC": mix.load_bundle(
            base, source_root, roots["mix"], "concat50", "V", subject, device),
    }
    return bundles


def evaluate_subject(base, v2, mix, gate, args, subject: int,
                     device: torch.device):
    project_root = args.experiment_root.parents[1]
    sys.path.insert(0, str(project_root))
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    import denoisers.inference_finetuned as ft_inference
    if args.finetuned_root is not None:
        ft_inference._FINETUNED_DIR = args.finetuned_root
        ft_inference.clear_ft_cache()
    clear_ft_cache = ft_inference.clear_ft_cache

    roots = {"v2": args.v2_root, "mix": args.mix_root,
             "gate": args.gate_root}
    raw_v, labels_v = base.load_subject(args.source_root, "V", subject)
    raw_a, labels_a = base.load_subject(args.source_root, "A", subject)
    if not np.array_equal(raw_v[..., :16], raw_a[..., :16]):
        raise RuntimeError("V/A waveform copies differ")
    labels = {"V": labels_v, "A": labels_a}
    raw_cont = base.segments_to_continuous(raw_v)
    clean = base.clean_filter(raw_v)
    clean_cont = base.segments_to_continuous(clean)
    bundles = load_bundles(
        base, v2, mix, gate, args.source_root, roots, subject, device)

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
            "status": "running", "subject": subject,
            "development_only": True, "checkpoint_task": args.task_name,
            "alphas": list(ALPHAS), "clean": metrics(clean), "cells": {},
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
                    print(f"[transfer] skip sub{subject}/{key}", flush=True)
                    continue
                restored = denoise_overlap_add(
                    noisy, denoiser, noise, task_name=args.task_name,
                    use_finetuned=True, device=str(device), window_size=512,
                    hop_size=256, trial_batch_size=8, window_batch=2048)
                alpha_metrics = {}
                for alpha in ALPHAS:
                    processed = noisy + np.float32(alpha) * (restored - noisy)
                    alpha_metrics[f"{alpha:g}"] = metrics(
                        base.continuous_to_segments(processed))
                manifest["cells"][key] = {
                    "denoiser": denoiser, "noise": noise, "snr_db": snr,
                    "noisy": noisy_metrics, "alpha_metrics": alpha_metrics,
                }
                base.atomic_json(path, manifest)
                print(f"[transfer] sub{subject}/{key}", flush=True)
        del injected
        clear_ft_cache()
        gc.collect()
        torch.cuda.empty_cache()
    manifest["status"] = "complete"
    base.atomic_json(path, manifest)
    print(f"[transfer] COMPLETE sub{subject}", flush=True)


def avg(values):
    return float(np.mean(list(values)))


def analyze(base, root: Path, subjects):
    manifests = []
    for subject in subjects:
        obj = json.loads(eval_path(root, subject).read_text(encoding="utf-8"))
        if obj.get("status") != "complete":
            raise RuntimeError(f"incomplete subject {subject}")
        manifests.append(obj)

    alpha_by_denoiser_noise = {}
    alpha_screen = {}
    for denoiser in DENOISERS:
        for noise in NOISES:
            key = f"{denoiser}|{noise}"
            candidates = []
            for alpha in ALPHAS:
                subject_values = {}
                for manifest in manifests:
                    values = []
                    for cell in manifest["cells"].values():
                        if cell["denoiser"] != denoiser or cell["noise"] != noise:
                            continue
                        for family in FAMILIES:
                            noisy = cell["noisy"][family]["macro_f1"]
                            processed = cell["alpha_metrics"][f"{alpha:g}"][family]["macro_f1"]
                            values.append(processed - noisy)
                    subject_values[str(manifest["subject"])] = avg(values)
                candidates.append({
                    "alpha": alpha,
                    "mean_recovery": avg(subject_values.values()),
                    "positive_subjects": sum(v > 0 for v in subject_values.values()),
                    "subject_values": subject_values,
                })
            chosen = max(candidates, key=lambda row: (
                row["mean_recovery"], row["positive_subjects"], -row["alpha"]))
            alpha_by_denoiser_noise[key] = chosen["alpha"]
            alpha_screen[key] = candidates

    min_positive_subjects = max(3, int(math.ceil(0.75 * len(subjects))))
    families = {}
    for family, (endpoint, decoder) in FAMILIES.items():
        subject_rows = {}
        denoiser_pool = {den: [] for den in DENOISERS}
        for manifest in manifests:
            clean = manifest["clean"][family]["macro_f1"]
            degradation, recovery = [], []
            per_den = {den: [] for den in DENOISERS}
            for cell in manifest["cells"].values():
                den = cell["denoiser"]
                alpha = alpha_by_denoiser_noise[f"{den}|{cell['noise']}"]
                noisy = cell["noisy"][family]["macro_f1"]
                processed = cell["alpha_metrics"][f"{alpha:g}"][family]["macro_f1"]
                degradation.append(clean - noisy)
                recovery.append(processed - noisy)
                per_den[den].append(processed - noisy)
            den_values = {den: avg(values) for den, values in per_den.items()}
            for den, value in den_values.items():
                denoiser_pool[den].append(value)
            subject_rows[str(manifest["subject"])] = {
                "clean": clean, "degradation": avg(degradation),
                "recovery": avg(recovery), "denoiser_recovery": den_values,
            }
        denoiser_recovery = {
            den: avg(values) for den, values in denoiser_pool.items()}
        row = {
            "endpoint": endpoint, "decoder": decoder,
            "mean_clean": avg(r["clean"] for r in subject_rows.values()),
            "mean_degradation": avg(r["degradation"] for r in subject_rows.values()),
            "mean_recovery": avg(r["recovery"] for r in subject_rows.values()),
            "positive_subjects": sum(r["recovery"] > 0 for r in subject_rows.values()),
            "n_subjects": len(subject_rows),
            "positive_denoisers": sum(v > 0 for v in denoiser_recovery.values()),
            "denoiser_recovery": denoiser_recovery,
            "subject_rows": subject_rows,
        }
        row["exploratory_gate_pass"] = bool(
            row["mean_clean"] >= 0.55 and row["mean_degradation"] >= 0.03 and
            row["mean_recovery"] >= 0.015 and
            row["positive_subjects"] >= min_positive_subjects and
            row["positive_denoisers"] >= 2)
        families[family] = row

    passed = [row for row in families.values() if row["exploratory_gate_pass"]]
    task_pass = bool(
        len(passed) >= 3 and
        {row["endpoint"] for row in passed} == {"V", "A"} and
        {row["decoder"] for row in passed} == {"TSception", "DeepConvNet"})
    payload = {
        "amendment_id": "emotion_deap_v2_seed_taskft_transfer_20260926",
        "development_only": True, "subjects": list(subjects),
        "selection_note": "alphas selected on seen-12; not confirmatory",
        "minimum_positive_subjects": min_positive_subjects,
        "alpha_by_denoiser_noise": alpha_by_denoiser_noise,
        "alpha_screen": alpha_screen, "families": families,
        "passed_families": len(passed), "task_level_exploratory_pass": task_pass,
    }
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    base.atomic_json(out / "summary.json", payload)
    lines = [
        "# DEAP transfer of SEED task-preserving denoisers", "",
        "Exploratory only: all alpha selection and evaluation use the 12 already-seen subjects.", "",
        "| Family | Clean | Degradation | Recovery | Positive subjects | Positive denoisers | Pass |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for family in FAMILIES:
        row = families[family]
        lines.append(
            f"| {row['endpoint']}|{row['decoder']} | {row['mean_clean']:.4f} | "
            f"{row['mean_degradation']:.4f} | {row['mean_recovery']:.4f} | "
            f"{row['positive_subjects']}/{row['n_subjects']} | "
            f"{row['positive_denoisers']}/3 | "
            f"{'PASS' if row['exploratory_gate_pass'] else 'FAIL'} |")
    lines.extend(["", "Selected alphas:", ""])
    for key in sorted(alpha_by_denoiser_noise):
        lines.append(f"- {key}: {alpha_by_denoiser_noise[key]:g}")
    lines.extend(["", f"Task exploratory gate: {'PASS' if task_pass else 'FAIL'}", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("evaluate", "analyze"), required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--experiment-root", type=Path, required=True)
    p.add_argument("--v2-root", type=Path, required=True)
    p.add_argument("--mix-root", type=Path, required=True)
    p.add_argument("--gate-root", type=Path, required=True)
    p.add_argument("--base-code", type=Path, required=True)
    p.add_argument("--v2-code", type=Path, required=True)
    p.add_argument("--mix-code", type=Path, required=True)
    p.add_argument("--gate-code", type=Path, required=True)
    p.add_argument("--task-name", default="emotion_seed_shared_sh4k_b02_id5_v1")
    p.add_argument("--finetuned-root", type=Path,
                   help="optional checkpoint root containing a task-name subdirectory")
    p.add_argument("--subjects", type=int, nargs="+", default=list(SEEN12))
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    base = load_module("deap_v1_base", args.base_code)
    v2 = load_module("deap_v2_base", args.v2_code)
    mix = load_module("deap_mix_base", args.mix_code)
    gate = load_module("deap_gate_base", args.gate_code)
    base.seed_all(MASTER_SEED)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.stage == "evaluate":
        for subject in args.subjects:
            evaluate_subject(base, v2, mix, gate, args, subject, device)
    else:
        analyze(base, args.experiment_root, args.subjects)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
