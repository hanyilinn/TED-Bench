#!/usr/bin/env python3
"""Three-seed A|DeepConvNet ensemble development branch for DEAP v2."""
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
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold, train_test_split


MASTER_SEED = 20260926
SUBJECTS = (0, 14, 16, 30)
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
NOISES = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 5.0)
SAFE_ALPHA = {"EEGDnet": 0.2, "EEGIFNet": 1.0, "SimpleCNN": 0.75}
NEW_MEMBERS = (1, 2)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def checkpoint_path(root: Path, member: int, subject: int, fold: int) -> Path:
    return root / "models" / f"member{member}" / f"sub{subject:02d}" / f"fold{fold}.pt"


def train_manifest_path(root: Path, member: int, subject: int) -> Path:
    return root / "train_manifests" / f"member{member}" / f"sub{subject:02d}.json"


def eval_manifest_path(root: Path, subject: int) -> Path:
    return root / "eval_manifests" / f"sub{subject:02d}.json"


def train_fold(base, mix, source_root: Path, experiment_root: Path,
               member: int, subject: int, fold: int, train_idx: np.ndarray,
               val_idx: np.ndarray, test_idx: np.ndarray, clean: np.ndarray,
               variant: np.ndarray, labels: np.ndarray, device: torch.device):
    seed = base.stable_seed(
        MASTER_SEED, "v2", "noise_augmented", "shared", "A",
        "DeepConvNet", subject, fold, "ensemble_member", member)
    base.seed_all(seed)
    hp = {"lr": 5e-4, "weight_decay": 1e-4, "batch_size": 64,
          "dropout": 0.25}
    model = mix.make_deepconv(base, source_root, device)
    train_trials = variant[train_idx]
    train_trial_labels = labels[train_idx]
    train_x = base.window_global_z(train_trials).reshape(-1, 28, 512)
    train_y = np.repeat(train_trial_labels, 15)
    counts = np.bincount(train_trial_labels, minlength=2).astype(np.float32)
    weights = len(train_trial_labels) / (2.0 * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x[:, None]), torch.from_numpy(train_y)),
        batch_size=hp["batch_size"], shuffle=True, generator=generator,
        pin_memory=True, num_workers=0)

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
            "epoch": epoch, "train_loss": total_loss / max(batches, 1),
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
        raise RuntimeError("ensemble member produced no best state")
    payload = {
        "amendment_id": "emotion_deap_v2_a_deepconv_three_seed_ensemble_20260926",
        "member": member, "endpoint": "A", "decoder": "DeepConvNet",
        "subject": subject, "fold": fold, "seed": seed,
        "train_idx": train_idx.tolist(), "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(), "hyperparameters": hp,
        "best_epoch": best_epoch, "best_selection_score": best_score,
        "history": history, "state_dict": best_state,
    }
    path = checkpoint_path(experiment_root, member, subject, fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)
    del model
    torch.cuda.empty_cache()
    return {k: v for k, v in payload.items() if k not in {"history", "state_dict"}}


def train_subject(base, mix, source_root: Path, experiment_root: Path,
                  member: int, subject: int, device: torch.device):
    clean, variant, assignment = mix.make_variant_data(
        base, source_root, experiment_root, subject, 0.5)
    _, labels = base.load_subject(source_root, "A", subject)
    skf = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=MASTER_SEED + subject)
    result = {"status": "running", "member": member, "subject": subject,
              "folds": []}
    path = train_manifest_path(experiment_root, member, subject)
    for fold, (trainval_idx, test_idx) in enumerate(skf.split(np.zeros(40), labels)):
        train_idx, val_idx = train_test_split(
            trainval_idx, test_size=0.2, stratify=labels[trainval_idx],
            random_state=base.stable_seed(
                MASTER_SEED, "A", subject, fold, "val"))
        model_path = checkpoint_path(experiment_root, member, subject, fold)
        if model_path.exists():
            saved = torch.load(model_path, map_location="cpu", weights_only=False)
            row = {k: v for k, v in saved.items()
                   if k not in {"history", "state_dict"}}
            print(f"[train] skip member{member}/sub{subject}/fold{fold}", flush=True)
        else:
            row = train_fold(base, mix, source_root, experiment_root, member,
                             subject, fold, train_idx, val_idx, test_idx,
                             clean, variant, labels, device)
            print(f"[train] member{member}/sub{subject}/fold{fold} "
                  f"epoch={row['best_epoch']} score={row['best_selection_score']:.4f}",
                  flush=True)
        result["folds"].append(row)
        base.atomic_json(path, result)
    result["status"] = "complete"
    result["assignment"] = {
        str(k): {"noise": v[0], "snr_db": v[1]}
        for k, v in sorted(assignment.items())}
    base.atomic_json(path, result)
    print(f"[train] COMPLETE member{member}/sub{subject}", flush=True)


def load_ensemble(base, mix, source_root: Path, experiment_root: Path,
                  v2_root: Path, subject: int, device: torch.device):
    bundle = []
    for fold in range(5):
        paths = [
            v2_root / "models" / "noise_augmented" / "shared" / "A" /
            "DeepConvNet" / f"sub{subject:02d}" / f"fold{fold}.pt",
            checkpoint_path(experiment_root, 1, subject, fold),
            checkpoint_path(experiment_root, 2, subject, fold),
        ]
        models, test_idx = [], None
        for path in paths:
            saved = torch.load(path, map_location="cpu", weights_only=False)
            current_idx = np.asarray(saved["test_idx"], dtype=np.int64)
            if test_idx is None:
                test_idx = current_idx
            elif not np.array_equal(test_idx, current_idx):
                raise RuntimeError(f"ensemble fold mismatch {path}")
            model = mix.make_deepconv(base, source_root, device)
            model.load_state_dict(saved["state_dict"])
            model.eval()
            models.append(model)
        bundle.append((test_idx, models))
    return bundle


def evaluate_ensemble(base, bundle, data: np.ndarray, labels: np.ndarray,
                      device: torch.device):
    trial_true, trial_pred, segment_true, segment_pred = [], [], [], []
    for test_idx, models in bundle:
        logits = np.mean([
            base.logits_for_trials(model, data[test_idx], device)
            for model in models
        ], axis=0)
        trial_true.extend(labels[test_idx].tolist())
        trial_pred.extend(logits.mean(axis=1).argmax(axis=1).tolist())
        segment_true.extend(np.repeat(labels[test_idx], 15).tolist())
        segment_pred.extend(logits.argmax(axis=2).reshape(-1).tolist())
    from sklearn.metrics import accuracy_score, f1_score
    return {
        "macro_f1": float(f1_score(trial_true, trial_pred, average="macro",
                                    zero_division=0)),
        "accuracy": float(accuracy_score(trial_true, trial_pred)),
        "segment_macro_f1": float(f1_score(
            segment_true, segment_pred, average="macro", zero_division=0)),
        "n_trials": 40, "n_segments": 600,
    }


def evaluate_subject(base, mix, source_root: Path, experiment_root: Path,
                     v2_root: Path, subject: int, device: torch.device):
    project_root = experiment_root.parents[1]
    sys.path.insert(0, str(project_root))
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache

    raw, labels = base.load_subject(source_root, "A", subject)
    raw_cont = base.segments_to_continuous(raw)
    clean_segments = base.clean_filter(raw)
    clean_cont = base.segments_to_continuous(clean_segments)
    bundle = load_ensemble(
        base, mix, source_root, experiment_root, v2_root, subject, device)
    path = eval_manifest_path(experiment_root, subject)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "status": "running", "subject": subject,
            "ensemble_members": 3, "safe_alpha_by_denoiser": SAFE_ALPHA,
            "clean": evaluate_ensemble(base, bundle, clean_segments, labels, device),
            "cells": {},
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
            noisy_metrics = evaluate_ensemble(
                base, bundle, base.continuous_to_segments(noisy), labels, device)
            for denoiser in DENOISERS:
                key = f"{denoiser}|{noise}|{snr:g}"
                if key in manifest["cells"]:
                    print(f"[eval] skip sub{subject}/{key}", flush=True)
                    continue
                restored = denoise_overlap_add(
                    noisy, denoiser, noise, task_name="", use_finetuned=False,
                    device=str(device), window_size=512, hop_size=256,
                    trial_batch_size=8)
                alpha = SAFE_ALPHA[denoiser]
                processed = noisy + np.float32(alpha) * (restored - noisy)
                manifest["cells"][key] = {
                    "denoiser": denoiser, "noise": noise, "snr_db": snr,
                    "alpha": alpha, "noisy": noisy_metrics,
                    "processed": evaluate_ensemble(
                        base, bundle, base.continuous_to_segments(processed),
                        labels, device),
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


def avg(values):
    return float(np.mean(list(values)))


def analyze(base, experiment_root: Path, v2_root: Path,
            mix_root: Path, subjects):
    manifests = []
    for subject in subjects:
        obj = json.loads(eval_manifest_path(experiment_root, subject).read_text(
            encoding="utf-8"))
        if obj.get("status") != "complete":
            raise RuntimeError(f"incomplete eval subject {subject}")
        manifests.append(obj)
    subject_rows = {}
    denoiser_pool = {den: [] for den in DENOISERS}
    for manifest in manifests:
        clean = manifest["clean"]["macro_f1"]
        degradation, recovery = [], []
        per_denoiser = {den: [] for den in DENOISERS}
        for cell in manifest["cells"].values():
            noisy = cell["noisy"]["macro_f1"]
            processed = cell["processed"]["macro_f1"]
            degradation.append(clean - noisy)
            recovery.append(processed - noisy)
            per_denoiser[cell["denoiser"]].append(processed - noisy)
        den_values = {den: avg(vals) for den, vals in per_denoiser.items()}
        for den, value in den_values.items():
            denoiser_pool[den].append(value)
        subject_rows[str(manifest["subject"])] = {
            "clean": clean, "degradation": avg(degradation),
            "recovery": avg(recovery), "denoiser_recovery": den_values,
        }
    denoiser_recovery = {
        den: avg(values) for den, values in denoiser_pool.items()}
    family = {
        "endpoint": "A", "decoder": "DeepConvNet-3seed-ensemble",
        "mean_clean": avg(row["clean"] for row in subject_rows.values()),
        "mean_degradation": avg(
            row["degradation"] for row in subject_rows.values()),
        "mean_recovery": avg(row["recovery"] for row in subject_rows.values()),
        "positive_subjects": sum(
            row["recovery"] > 0 for row in subject_rows.values()),
        "n_subjects": len(subject_rows),
        "positive_denoisers": sum(value > 0 for value in denoiser_recovery.values()),
        "denoiser_recovery": denoiser_recovery, "subject_rows": subject_rows,
    }
    family["development_gate_pass"] = bool(
        family["mean_clean"] >= 0.55 and family["mean_degradation"] >= 0.03 and
        family["mean_recovery"] >= 0.015 and family["positive_subjects"] >= 3 and
        family["positive_denoisers"] >= 2)
    v2 = json.loads((v2_root / "analysis_dev_alpha" / "summary.json").read_text(
        encoding="utf-8"))
    mix_summary = json.loads((mix_root / "analysis_dev" / "summary.json").read_text(
        encoding="utf-8"))
    frozen = {
        "V|TSception": v2["protocols"]["noise_augmented"]["families"]["V|TSception"],
        "A|TSception": v2["protocols"]["noise_augmented"]["families"]["A|TSception"],
        "V|DeepConvNet": mix_summary["arms"]["concat50"]["V"],
    }
    task_pass = bool(family["development_gate_pass"] and all(
        row["development_gate_pass"] for row in frozen.values()))
    payload = {
        "amendment_id": "emotion_deap_v2_a_deepconv_three_seed_ensemble_20260926",
        "development_only": True, "subjects": list(subjects),
        "safe_alpha_by_denoiser": SAFE_ALPHA,
        "target_family": family, "frozen_passing_families": frozen,
        "combined_task_development_gate_pass": task_pass,
        "method_gate_enabled": task_pass,
    }
    out = experiment_root / "analysis_dev"
    out.mkdir(parents=True, exist_ok=True)
    base.atomic_json(out / "summary.json", payload)
    lines = [
        "# DEAP v2 A|DeepConvNet three-seed ensemble", "",
        "Development subjects only; all ensemble members and residual strengths were fixed before evaluation.", "",
        "| Family | Clean | Degradation | Recovery | Positive subjects | Positive denoisers | Pass |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for key, row in frozen.items():
        lines.append(
            f"| {key} | {row['mean_clean']:.4f} | {row['mean_degradation']:.4f} | "
            f"{row['mean_recovery']:.4f} | {row['positive_subjects']}/{row['n_subjects']} | "
            f"{row['positive_denoisers']}/3 | PASS |")
    lines.append(
        f"| A|DeepConvNet-3seed | {family['mean_clean']:.4f} | "
        f"{family['mean_degradation']:.4f} | {family['mean_recovery']:.4f} | "
        f"{family['positive_subjects']}/{family['n_subjects']} | "
        f"{family['positive_denoisers']}/3 | "
        f"{'PASS' if family['development_gate_pass'] else 'FAIL'} |")
    lines.extend(["", f"Combined task development gate: {'PASS' if task_pass else 'FAIL'}", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("train", "evaluate", "analyze"),
                   required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--experiment-root", type=Path, required=True)
    p.add_argument("--v2-root", type=Path, required=True)
    p.add_argument("--mix-root", type=Path, required=True)
    p.add_argument("--base-code", type=Path, required=True)
    p.add_argument("--mix-code", type=Path, required=True)
    p.add_argument("--member", type=int, choices=NEW_MEMBERS)
    p.add_argument("--subjects", type=int, nargs="+", default=list(SUBJECTS))
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    base = load_module("deap_v1_base", args.base_code)
    mix = load_module("deap_mix_base", args.mix_code)
    base.seed_all(MASTER_SEED)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.stage == "train":
        if args.member is None:
            raise SystemExit("--member required for train")
        for subject in args.subjects:
            train_subject(base, mix, args.source_root, args.experiment_root,
                          args.member, subject, device)
    elif args.stage == "evaluate":
        for subject in args.subjects:
            evaluate_subject(base, mix, args.source_root, args.experiment_root,
                             args.v2_root, subject, device)
    else:
        analyze(base, args.experiment_root, args.v2_root,
                args.mix_root, args.subjects)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
