#!/usr/bin/env python3
"""Development-only DeepConvNet 2x2 mix/coverage experiment for DEAP v2."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold, train_test_split


MASTER_SEED = 20260926
DEV_SUBJECTS = (0, 14, 16, 30)
ENDPOINTS = ("V", "A")
NOISES = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 5.0)
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
NEW_ARMS = ("replace100", "concat50", "concat100")
ALL_ARMS = ("replace50",) + NEW_ARMS
ALPHAS = {"EOG": 1.0, "EMG": 0.75, "ECG": 0.75, "motion": 0.75}


def load_base(base_code: Path):
    sys.path.insert(0, str(base_code))
    import run_emotion_deap_v1 as base
    return base


def arm_spec(arm: str) -> tuple[str, float]:
    table = {
        "replace50": ("replacement", 0.5),
        "replace100": ("replacement", 1.0),
        "concat50": ("concatenation", 0.5),
        "concat100": ("concatenation", 1.0),
    }
    return table[arm]


def checkpoint_path(root: Path, arm: str, endpoint: str,
                    subject: int, fold: int) -> Path:
    return root / "models" / arm / endpoint / f"sub{subject:02d}" / f"fold{fold}.pt"


def train_manifest_path(root: Path, arm: str, subject: int) -> Path:
    return root / "train_manifests" / arm / f"sub{subject:02d}.json"


def eval_manifest_path(root: Path, subject: int) -> Path:
    return root / "eval_manifests" / f"sub{subject:02d}.json"


def build_assignments(base, subject: int):
    """Reproduce v2 50% assignment exactly, then extend it to all trials."""
    rng = np.random.default_rng(base.stable_seed(MASTER_SEED, "v2_mix", subject))
    perm = rng.permutation(40)
    conditions = list(product(NOISES, SNRS))
    first_conditions = [conditions[i % len(conditions)] for i in range(20)]
    rng.shuffle(first_conditions)
    assignment50 = {
        int(trial): (str(noise), float(snr))
        for trial, (noise, snr) in zip(perm[:20], first_conditions)
    }
    extension_conditions = [conditions[i % len(conditions)] for i in range(20)]
    rng.shuffle(extension_conditions)
    assignment100 = dict(assignment50)
    assignment100.update({
        int(trial): (str(noise), float(snr))
        for trial, (noise, snr) in zip(perm[20:], extension_conditions)
    })
    return assignment50, assignment100


def make_variant_data(base, source_root: Path, experiment_root: Path,
                      subject: int, coverage: float):
    project_root = experiment_root.parents[1]
    sys.path.insert(0, str(project_root))
    from utils.noise_injector_v2 import NoiseInjectorV2

    raw, _ = base.load_subject(source_root, "V", subject)
    clean_segments = base.clean_filter(raw)
    clean_cont = base.segments_to_continuous(clean_segments)
    raw_cont = base.segments_to_continuous(raw)
    variant_cont = clean_cont.copy()
    assignment50, assignment100 = build_assignments(base, subject)
    assignment = assignment50 if coverage == 0.5 else assignment100
    injector = NoiseInjectorV2(
        sfreq=128.0,
        seed=base.stable_seed(MASTER_SEED, "v2_train_injector", subject),
        artifact_partition="train", split_seed=1,
        channel_names=list(base.CHANNELS),
    )
    for noise in NOISES:
        injected = injector.inject_dB(
            raw_cont, noise, snr_db=list(SNRS),
            seed=base.stable_seed(MASTER_SEED, "v2_train", subject, noise))
        if not np.allclose(injected["clean"][:40], clean_cont,
                           rtol=2e-5, atol=2e-5):
            raise RuntimeError(f"training injector clean mismatch for {noise}")
        for snr_index, snr in enumerate(SNRS):
            indices = np.asarray([
                trial for trial, condition in assignment.items()
                if condition == (noise, snr)
            ], dtype=np.int64)
            if len(indices):
                start = snr_index * 40
                variant_cont[indices] = injected["noisy"][start:start + 40][indices]
        del injected
        gc.collect()
    return clean_segments, base.continuous_to_segments(variant_cont), assignment


def make_deepconv(base, source_root: Path, device: torch.device):
    _, deep_conv = base.import_models(source_root)
    return deep_conv(nChan=28, nTime=512, nClass=2, dropoutP=0.25).to(device)


def train_fold(base, source_root: Path, experiment_root: Path, arm: str,
               endpoint: str, subject: int, fold: int, train_idx: np.ndarray,
               val_idx: np.ndarray, test_idx: np.ndarray, clean: np.ndarray,
               variant: np.ndarray, assignment: dict, labels: np.ndarray,
               device: torch.device):
    mix_mode, _ = arm_spec(arm)
    seed = base.stable_seed(
        MASTER_SEED, "v2", "noise_augmented", "shared", endpoint,
        "DeepConvNet", subject, fold)
    base.seed_all(seed)
    hp = {"lr": 5e-4, "weight_decay": 1e-4, "batch_size": 64,
          "dropout": 0.25}
    model = make_deepconv(base, source_root, device)

    if mix_mode == "replacement":
        train_trials = variant[train_idx]
        train_trial_labels = labels[train_idx]
    else:
        assigned_train = np.asarray(
            [int(i) for i in train_idx if int(i) in assignment], dtype=np.int64)
        train_trials = np.concatenate([clean[train_idx], variant[assigned_train]], axis=0)
        train_trial_labels = np.concatenate(
            [labels[train_idx], labels[assigned_train]], axis=0)
    train_x = base.window_global_z(train_trials).reshape(-1, 28, 512)
    train_y = np.repeat(train_trial_labels, 15)
    counts = np.bincount(train_trial_labels, minlength=2).astype(np.float32)
    class_weights = len(train_trial_labels) / (2.0 * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x[:, None]), torch.from_numpy(train_y)),
        batch_size=hp["batch_size"], shuffle=True, generator=generator,
        pin_memory=True, num_workers=0,
    )

    best_score, best_epoch, best_state, stale = -1.0, 0, None, 0
    history = []
    for epoch in range(1, 121):
        model.train()
        total_loss, batches = 0.0, 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1
        clean_val = base.evaluate_model(model, clean[val_idx], labels[val_idx], device)
        variant_val = base.evaluate_model(
            model, variant[val_idx], labels[val_idx], device)
        score = 0.5 * (clean_val["macro_f1"] + variant_val["macro_f1"])
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / max(batches, 1),
            "clean_val_macro_f1": clean_val["macro_f1"],
            "variant_val_macro_f1": variant_val["macro_f1"],
            "selection_score": score,
        })
        if score > best_score + 1e-8:
            best_score, best_epoch = score, epoch
            best_state = {name: tensor.detach().cpu().clone()
                          for name, tensor in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch >= 20 and stale >= 15:
            break
    if best_state is None:
        raise RuntimeError("DeepConvNet factorial training produced no best state")
    payload = {
        "amendment_id": "emotion_deap_v2_deepconv_mix_factorial_20260926",
        "arm": arm, "mix_mode": mix_mode, "coverage": arm_spec(arm)[1],
        "endpoint": endpoint, "decoder": "DeepConvNet",
        "subject": subject, "fold": fold, "seed": seed,
        "train_idx": train_idx.tolist(), "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(), "n_training_trials": len(train_trial_labels),
        "hyperparameters": hp, "best_epoch": best_epoch,
        "best_selection_score": best_score, "history": history,
        "state_dict": best_state,
    }
    path = checkpoint_path(experiment_root, arm, endpoint, subject, fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)
    del model
    torch.cuda.empty_cache()
    return {k: v for k, v in payload.items() if k not in {"history", "state_dict"}}


def train_subject(base, source_root: Path, experiment_root: Path,
                  arm: str, subject: int, device: torch.device):
    _, coverage = arm_spec(arm)
    clean, variant, assignment = make_variant_data(
        base, source_root, experiment_root, subject, coverage)
    manifest_path = train_manifest_path(experiment_root, arm, subject)
    result = {
        "status": "running", "arm": arm, "subject": subject,
        "mix_mode": arm_spec(arm)[0], "coverage": coverage,
        "assignment": {str(k): {"noise": v[0], "snr_db": v[1]}
                       for k, v in sorted(assignment.items())},
        "families": {},
    }
    for endpoint in ENDPOINTS:
        _, labels = base.load_subject(source_root, endpoint, subject)
        skf = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=MASTER_SEED + subject)
        folds = []
        for fold, (trainval_idx, test_idx) in enumerate(
                skf.split(np.zeros(40), labels)):
            train_idx, val_idx = train_test_split(
                trainval_idx, test_size=0.2, stratify=labels[trainval_idx],
                random_state=base.stable_seed(
                    MASTER_SEED, endpoint, subject, fold, "val"))
            path = checkpoint_path(experiment_root, arm, endpoint, subject, fold)
            if path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=False)
                fold_result = {k: v for k, v in saved.items()
                               if k not in {"history", "state_dict"}}
                print(f"[train] skip {arm}/{endpoint}/sub{subject}/fold{fold}",
                      flush=True)
            else:
                fold_result = train_fold(
                    base, source_root, experiment_root, arm, endpoint, subject,
                    fold, train_idx, val_idx, test_idx, clean, variant,
                    assignment, labels, device)
                print(f"[train] {arm}/{endpoint}/sub{subject}/fold{fold} "
                      f"epoch={fold_result['best_epoch']} "
                      f"score={fold_result['best_selection_score']:.4f}",
                      flush=True)
            folds.append(fold_result)
        result["families"][endpoint] = folds
        base.atomic_json(manifest_path, result)
    result["status"] = "complete"
    base.atomic_json(manifest_path, result)
    print(f"[train] COMPLETE {arm}/sub{subject}", flush=True)


def load_bundle(base, source_root: Path, experiment_root: Path, arm: str,
                endpoint: str, subject: int, device: torch.device):
    bundle = []
    for fold in range(5):
        saved = torch.load(
            checkpoint_path(experiment_root, arm, endpoint, subject, fold),
            map_location="cpu", weights_only=False)
        model = make_deepconv(base, source_root, device)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        bundle.append((np.asarray(saved["test_idx"], dtype=np.int64), model))
    return bundle


def evaluate_subject(base, source_root: Path, experiment_root: Path,
                     subject: int, device: torch.device):
    project_root = experiment_root.parents[1]
    sys.path.insert(0, str(project_root))
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache

    raw_v, labels_v = base.load_subject(source_root, "V", subject)
    raw_a, labels_a = base.load_subject(source_root, "A", subject)
    if not np.array_equal(raw_v[..., :16], raw_a[..., :16]):
        raise RuntimeError("V/A waveform copies differ")
    labels = {"V": labels_v, "A": labels_a}
    raw_cont = base.segments_to_continuous(raw_v)
    clean_segments = base.clean_filter(raw_v)
    clean_cont = base.segments_to_continuous(clean_segments)
    bundles = {
        (arm, endpoint): load_bundle(
            base, source_root, experiment_root, arm, endpoint, subject, device)
        for arm in NEW_ARMS for endpoint in ENDPOINTS
    }

    def metrics(segments):
        return {
            arm: {
                endpoint: base.evaluate_bundle(
                    bundles[(arm, endpoint)], segments, labels[endpoint], device)
                for endpoint in ENDPOINTS
            }
            for arm in NEW_ARMS
        }

    path = eval_manifest_path(experiment_root, subject)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "status": "running", "subject": subject,
            "fixed_alpha_by_noise": ALPHAS,
            "clean": metrics(clean_segments), "cells": {},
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
            raise RuntimeError(f"test injector clean mismatch for {noise}")
        for snr_index, snr in enumerate(SNRS):
            noisy = injected["noisy"][snr_index * 40:(snr_index + 1) * 40]
            noisy_metrics = metrics(base.continuous_to_segments(noisy))
            for denoiser in DENOISERS:
                key = f"{denoiser}|{noise}|{snr:g}"
                if key in manifest["cells"]:
                    print(f"[eval] skip sub{subject}/{key}", flush=True)
                    continue
                restored = denoise_overlap_add(
                    noisy, denoiser, noise, task_name="", use_finetuned=False,
                    device=str(device), window_size=512, hop_size=256,
                    trial_batch_size=8)
                processed = noisy + np.float32(ALPHAS[noise]) * (restored - noisy)
                manifest["cells"][key] = {
                    "denoiser": denoiser, "noise": noise, "snr_db": snr,
                    "alpha": ALPHAS[noise], "noisy": noisy_metrics,
                    "processed": metrics(base.continuous_to_segments(processed)),
                }
                base.atomic_json(path, manifest)
                print(f"[eval] sub{subject}/{key}", flush=True)
                clear_cache()
                gc.collect()
                torch.cuda.empty_cache()
        del injected
        gc.collect()
    manifest["status"] = "complete"
    base.atomic_json(path, manifest)
    print(f"[eval] COMPLETE sub{subject}", flush=True)


def average(values):
    return float(np.mean(list(values)))


def summarize_new_arm(manifests, arm: str, endpoint: str):
    subject_rows = {}
    denoiser_pool = {den: [] for den in DENOISERS}
    for manifest in manifests:
        subject = str(manifest["subject"])
        clean = manifest["clean"][arm][endpoint]["macro_f1"]
        degradation, recovery = [], []
        per_denoiser = {den: [] for den in DENOISERS}
        for cell in manifest["cells"].values():
            noisy = cell["noisy"][arm][endpoint]["macro_f1"]
            processed = cell["processed"][arm][endpoint]["macro_f1"]
            degradation.append(clean - noisy)
            recovery.append(processed - noisy)
            per_denoiser[cell["denoiser"]].append(processed - noisy)
        den_values = {den: average(vals) for den, vals in per_denoiser.items()}
        for den, value in den_values.items():
            denoiser_pool[den].append(value)
        subject_rows[subject] = {
            "clean": clean, "degradation": average(degradation),
            "recovery": average(recovery), "denoiser_recovery": den_values,
        }
    denoiser_recovery = {
        den: average(values) for den, values in denoiser_pool.items()}
    mean_clean = average(row["clean"] for row in subject_rows.values())
    mean_degradation = average(
        row["degradation"] for row in subject_rows.values())
    mean_recovery = average(row["recovery"] for row in subject_rows.values())
    positive_subjects = sum(row["recovery"] > 0 for row in subject_rows.values())
    positive_denoisers = sum(value > 0 for value in denoiser_recovery.values())
    passed = bool(mean_clean >= 0.55 and mean_degradation >= 0.03 and
                  mean_recovery >= 0.015 and positive_subjects >= 3 and
                  positive_denoisers >= 2)
    return {
        "endpoint": endpoint, "decoder": "DeepConvNet",
        "mean_clean": mean_clean, "mean_degradation": mean_degradation,
        "mean_recovery": mean_recovery,
        "positive_subjects": positive_subjects, "n_subjects": len(subject_rows),
        "positive_denoisers": positive_denoisers,
        "denoiser_recovery": denoiser_recovery,
        "subject_rows": subject_rows, "development_gate_pass": passed,
    }


def analyze(base, experiment_root: Path, v2_root: Path, subjects):
    manifests = []
    for subject in subjects:
        obj = json.loads(eval_manifest_path(experiment_root, subject).read_text(
            encoding="utf-8"))
        if obj.get("status") != "complete":
            raise RuntimeError(f"incomplete evaluation for subject {subject}")
        manifests.append(obj)
    v2_summary = json.loads((v2_root / "analysis_dev_alpha" / "summary.json").read_text(
        encoding="utf-8"))
    baseline = v2_summary["protocols"]["noise_augmented"]["families"]
    arms = {
        "replace50": {endpoint: baseline[f"{endpoint}|DeepConvNet"]
                      for endpoint in ENDPOINTS}
    }
    for arm in NEW_ARMS:
        arms[arm] = {
            endpoint: summarize_new_arm(manifests, arm, endpoint)
            for endpoint in ENDPOINTS
        }

    eligible = [arm for arm in NEW_ARMS
                if all(arms[arm][ep]["development_gate_pass"] for ep in ENDPOINTS)]
    selected = None
    if eligible:
        def rank(arm):
            recoveries = [arms[arm][ep]["mean_recovery"] for ep in ENDPOINTS]
            coverage = arm_spec(arm)[1]
            is_concat = int(arm_spec(arm)[0] == "concatenation")
            return (min(r - 0.015 for r in recoveries), average(recoveries),
                    -coverage, is_concat)
        selected = max(eligible, key=rank)

    effects = {}
    for metric in ("mean_clean", "mean_degradation", "mean_recovery"):
        for endpoint in ENDPOINTS:
            y = {arm: arms[arm][endpoint][metric] for arm in ALL_ARMS}
            effects[f"{endpoint}|{metric}"] = {
                "concatenation_minus_replacement":
                    0.5 * (y["concat50"] + y["concat100"]) -
                    0.5 * (y["replace50"] + y["replace100"]),
                "coverage100_minus_coverage50":
                    0.5 * (y["replace100"] + y["concat100"]) -
                    0.5 * (y["replace50"] + y["concat50"]),
                "interaction_difference_of_differences":
                    (y["concat100"] - y["concat50"]) -
                    (y["replace100"] - y["replace50"]),
            }

    ts_families = {endpoint: baseline[f"{endpoint}|TSception"]
                   for endpoint in ENDPOINTS}
    ts_pass = all(row["development_gate_pass"] for row in ts_families.values())
    task_pass = bool(selected is not None and ts_pass)
    payload = {
        "amendment_id": "emotion_deap_v2_deepconv_mix_factorial_20260926",
        "development_only": True, "subjects": list(subjects),
        "fixed_alpha_by_noise": ALPHAS, "arms": arms,
        "factorial_effects": effects, "eligible_new_arms": eligible,
        "selected_deepconv_arm": selected,
        "existing_noise_augmented_tsception_families": ts_families,
        "combined_task_development_gate_pass": task_pass,
        "method_gate_enabled": task_pass,
    }
    out = experiment_root / "analysis_dev"
    out.mkdir(parents=True, exist_ok=True)
    base.atomic_json(out / "summary.json", payload)
    lines = [
        "# DEAP v2 DeepConvNet mix/coverage factorial", "",
        "Development subjects only. The v2 noise-augmented replace50 cell is reused; all residual alphas are fixed before these runs.", "",
        "| Arm | Endpoint | Clean | Degradation | Recovery | Positive subjects | Positive denoisers | Pass |",
        "|---|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for arm in ALL_ARMS:
        for endpoint in ENDPOINTS:
            row = arms[arm][endpoint]
            lines.append(
                f"| {arm} | {endpoint} | {row['mean_clean']:.4f} | "
                f"{row['mean_degradation']:.4f} | {row['mean_recovery']:.4f} | "
                f"{row['positive_subjects']}/{row['n_subjects']} | "
                f"{row['positive_denoisers']}/3 | "
                f"{'PASS' if row['development_gate_pass'] else 'FAIL'} |")
    lines.extend([
        "", f"Selected DeepConvNet arm: {selected or 'none'}",
        f"Combined task development gate: {'PASS' if task_pass else 'FAIL'}", "",
        "## Factorial effects", "",
        "Effects are descriptive development-screen contrasts at the family-mean level.", "",
        "| Family metric | Concat - replace | 100% - 50% | Interaction |",
        "|---|---:|---:|---:|",
    ])
    for key, row in effects.items():
        lines.append(
            f"| {key} | {row['concatenation_minus_replacement']:.4f} | "
            f"{row['coverage100_minus_coverage50']:.4f} | "
            f"{row['interaction_difference_of_differences']:.4f} |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("train", "evaluate", "analyze"),
                        required=True)
    parser.add_argument("--source-root", type=Path,
                        default=Path("/data2/ylhan2025/10_TSception-main/train_decode"))
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--v2-root", type=Path, required=True)
    parser.add_argument("--base-code", type=Path, required=True)
    parser.add_argument("--arm", choices=NEW_ARMS)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(DEV_SUBJECTS))
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    base = load_base(args.base_code)
    base.seed_all(MASTER_SEED)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.stage == "train":
        if args.arm is None:
            raise SystemExit("--arm is required for train")
        for subject in args.subjects:
            train_subject(base, args.source_root, args.experiment_root,
                          args.arm, subject, device)
    elif args.stage == "evaluate":
        for subject in args.subjects:
            evaluate_subject(base, args.source_root, args.experiment_root,
                             subject, device)
    else:
        analyze(base, args.experiment_root, args.v2_root, args.subjects)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
