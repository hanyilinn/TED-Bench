#!/usr/bin/env python3
"""Pre-registered DEAP waveform benchmark for task-oriented EEG denoising."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


MASTER_SEED = 20260926
DEV_SUBJECTS = (0, 14, 16, 30)
ENDPOINTS = ("V", "A")
DECODERS = ("TSception", "DeepConvNet")
NOISES = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 5.0)
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0)
CHANNELS = (
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5",
    "CP1", "P3", "P7", "PO3", "O1", "Fp2", "AF4", "F4", "F8",
    "FC6", "FC2", "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
)


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def stable_seed(*parts: object) -> int:
    raw = "/".join(map(str, parts)).encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def source_file(source_root: Path, endpoint: str, subject: int) -> Path:
    return source_root / f"data_raw_DEAP_{endpoint}" / f"sub{subject}.hdf"


def load_subject(source_root: Path, endpoint: str, subject: int):
    path = source_file(source_root, endpoint, subject)
    with h5py.File(path, "r") as handle:
        data = np.asarray(handle["data"], dtype=np.float32)
        label = np.asarray(handle["label"])
    if data.shape != (40, 15, 1, 28, 512):
        raise RuntimeError(f"unexpected DEAP data shape {path}: {data.shape}")
    if label.shape != (40, 15):
        raise RuntimeError(f"unexpected DEAP label shape {path}: {label.shape}")
    if not np.all(label == label[:, :1]):
        raise RuntimeError(f"trial labels vary across segments: {path}")
    data = data[:, :, 0]
    labels = label[:, 0].astype(np.int64)
    if set(np.unique(labels)) != {0, 1}:
        raise RuntimeError(f"non-binary labels in {path}: {np.unique(labels)}")
    if not np.isfinite(data).all():
        raise RuntimeError(f"nonfinite source data in {path}")
    return data, labels


def segments_to_continuous(data: np.ndarray) -> np.ndarray:
    return data.transpose(0, 2, 1, 3).reshape(data.shape[0], data.shape[2], -1)


def continuous_to_segments(data: np.ndarray) -> np.ndarray:
    if data.shape != (40, 28, 7680):
        raise RuntimeError(f"unexpected continuous shape: {data.shape}")
    return data.reshape(40, 28, 15, 512).transpose(0, 2, 1, 3)


def clean_filter(data: np.ndarray) -> np.ndarray:
    continuous = segments_to_continuous(data)
    sos = butter(3, [1.0 / 64.0, 45.0 / 64.0], btype="band", output="sos")
    filtered = sosfiltfilt(sos, continuous, axis=-1).astype(np.float32)
    if not np.isfinite(filtered).all():
        raise RuntimeError("nonfinite data after clean filter")
    return continuous_to_segments(filtered)


def window_global_z(data: np.ndarray) -> np.ndarray:
    data = np.asarray(data, dtype=np.float32)
    mean = data.mean(axis=(-2, -1), keepdims=True)
    std = data.std(axis=(-2, -1), keepdims=True)
    out = (data - mean) / np.maximum(std, 1e-6)
    if not np.isfinite(out).all():
        raise RuntimeError("nonfinite decoder input")
    return out.astype(np.float32, copy=False)


def import_models(source_root: Path):
    sys.path.insert(0, str(source_root))
    from networks import TSception
    from baselines import deepConvNet
    return TSception, deepConvNet


def make_model(source_root: Path, decoder: str) -> nn.Module:
    TSception, deepConvNet = import_models(source_root)
    if decoder == "TSception":
        return TSception(
            num_classes=2, input_size=(1, 28, 512), sampling_rate=128,
            num_T=15, num_S=15, hidden=32, dropout_rate=0.5,
        )
    if decoder == "DeepConvNet":
        return deepConvNet(nChan=28, nTime=512, nClass=2, dropoutP=0.25)
    raise ValueError(decoder)


def hyperparameters(decoder: str) -> dict:
    if decoder == "TSception":
        return {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64}
    return {"lr": 5e-4, "weight_decay": 1e-4, "batch_size": 64}


@torch.no_grad()
def logits_for_trials(model: nn.Module, trials: np.ndarray, device: torch.device,
                      batch_size: int = 128) -> np.ndarray:
    model.eval()
    trials = window_global_z(trials)
    flat = trials.reshape(-1, 28, 512)
    output = []
    for start in range(0, len(flat), batch_size):
        x = torch.from_numpy(flat[start:start + batch_size, None]).to(
            device, non_blocking=True)
        output.append(model(x).detach().cpu().numpy())
    logits = np.concatenate(output, axis=0).reshape(len(trials), 15, 2)
    return logits


def metrics_from_logits(logits: np.ndarray, labels: np.ndarray) -> dict:
    trial_pred = logits.mean(axis=1).argmax(axis=1)
    segment_pred = logits.argmax(axis=2).reshape(-1)
    segment_true = np.repeat(labels, logits.shape[1])
    return {
        "macro_f1": float(f1_score(labels, trial_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, trial_pred)),
        "segment_macro_f1": float(f1_score(
            segment_true, segment_pred, average="macro", zero_division=0)),
        "n_trials": int(len(labels)),
        "n_segments": int(len(segment_true)),
    }


def evaluate_model(model: nn.Module, trials: np.ndarray, labels: np.ndarray,
                   device: torch.device) -> dict:
    return metrics_from_logits(logits_for_trials(model, trials, device), labels)


def train_fold(source_root: Path, endpoint: str, decoder: str, subject: int,
               fold: int, train_idx: np.ndarray, val_idx: np.ndarray,
               test_idx: np.ndarray, data: np.ndarray, labels: np.ndarray,
               model_path: Path, device: torch.device) -> dict:
    seed = stable_seed(MASTER_SEED, endpoint, decoder, subject, fold)
    seed_all(seed)
    hp = hyperparameters(decoder)
    model = make_model(source_root, decoder).to(device)

    train_x = window_global_z(data[train_idx]).reshape(-1, 28, 512)
    train_y_trials = labels[train_idx]
    train_y = np.repeat(train_y_trials, 15)
    counts = np.bincount(train_y_trials, minlength=2).astype(np.float32)
    class_weights = len(train_y_trials) / (2.0 * np.maximum(counts, 1.0))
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

    best_score = -1.0
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, 121):
        model.train()
        total_loss = 0.0
        batches = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1
        val = evaluate_model(model, data[val_idx], labels[val_idx], device)
        history.append({"epoch": epoch, "train_loss": total_loss / max(batches, 1),
                        "val_macro_f1": val["macro_f1"],
                        "val_accuracy": val["accuracy"]})
        if val["macro_f1"] > best_score + 1e-8:
            best_score = val["macro_f1"]
            best_epoch = epoch
            best_state = {name: tensor.detach().cpu().clone()
                          for name, tensor in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch >= 20 and stale >= 15:
            break

    if best_state is None:
        raise RuntimeError("training produced no best state")
    model.load_state_dict(best_state)
    test = evaluate_model(model, data[test_idx], labels[test_idx], device)
    payload = {
        "protocol_id": "emotion_deap_v1_20260926",
        "endpoint": endpoint, "decoder": decoder, "subject": subject,
        "fold": fold, "seed": seed,
        "train_idx": train_idx.tolist(), "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(), "hyperparameters": hp,
        "best_epoch": best_epoch, "best_val_macro_f1": best_score,
        "clean_test": test, "history": history,
        "state_dict": best_state,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temp = model_path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(model_path)
    return {key: value for key, value in payload.items()
            if key not in {"state_dict", "history"}}


def train_subject(source_root: Path, experiment_root: Path, endpoint: str,
                  decoder: str, subject: int, device: torch.device) -> dict:
    raw, labels = load_subject(source_root, endpoint, subject)
    data = clean_filter(raw)
    skf = StratifiedKFold(n_splits=5, shuffle=True,
                          random_state=MASTER_SEED + subject)
    folds = []
    for fold, (trainval_idx, test_idx) in enumerate(skf.split(np.zeros(40), labels)):
        train_idx, val_idx = train_test_split(
            trainval_idx, test_size=0.2, stratify=labels[trainval_idx],
            random_state=stable_seed(MASTER_SEED, endpoint, subject, fold, "val"),
        )
        path = (experiment_root / "models" / endpoint / decoder /
                f"sub{subject:02d}" / f"fold{fold}.pt")
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=False)
            folds.append({key: value for key, value in saved.items()
                          if key not in {"state_dict", "history"}})
            print(f"[train] skip existing {endpoint}/{decoder}/sub{subject}/fold{fold}",
                  flush=True)
            continue
        result = train_fold(source_root, endpoint, decoder, subject, fold,
                            train_idx, val_idx, test_idx, data, labels, path, device)
        folds.append(result)
        print(f"[train] {endpoint}/{decoder}/sub{subject}/fold{fold} "
              f"epoch={result['best_epoch']} val={result['best_val_macro_f1']:.4f} "
              f"test={result['clean_test']['macro_f1']:.4f}", flush=True)
    manifest = {
        "status": "complete", "endpoint": endpoint, "decoder": decoder,
        "subject": subject, "folds": folds,
        "mean_clean_macro_f1": float(np.mean(
            [fold["clean_test"]["macro_f1"] for fold in folds])),
    }
    atomic_json(experiment_root / "train_manifests" / endpoint / decoder /
                f"sub{subject:02d}.json", manifest)
    return manifest


def load_model_bundle(source_root: Path, experiment_root: Path, endpoint: str,
                      decoder: str, subject: int, device: torch.device):
    bundle = []
    for fold in range(5):
        path = (experiment_root / "models" / endpoint / decoder /
                f"sub{subject:02d}" / f"fold{fold}.pt")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        model = make_model(source_root, decoder).to(device)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        bundle.append((np.asarray(saved["test_idx"], dtype=np.int64), model))
    return bundle


def evaluate_bundle(bundle, data: np.ndarray, labels: np.ndarray,
                    device: torch.device) -> dict:
    trial_true, trial_pred = [], []
    segment_true, segment_pred = [], []
    for test_idx, model in bundle:
        logits = logits_for_trials(model, data[test_idx], device)
        trial_true.extend(labels[test_idx].tolist())
        trial_pred.extend(logits.mean(axis=1).argmax(axis=1).tolist())
        segment_true.extend(np.repeat(labels[test_idx], 15).tolist())
        segment_pred.extend(logits.argmax(axis=2).reshape(-1).tolist())
    if len(trial_true) != 40:
        raise RuntimeError(f"fold test coverage is {len(trial_true)}, expected 40")
    return {
        "macro_f1": float(f1_score(trial_true, trial_pred, average="macro",
                                   zero_division=0)),
        "accuracy": float(accuracy_score(trial_true, trial_pred)),
        "segment_macro_f1": float(f1_score(
            segment_true, segment_pred, average="macro", zero_division=0)),
        "n_trials": 40, "n_segments": 600,
    }


def evaluate_condition(bundles: dict, labels: dict, segments: np.ndarray,
                       device: torch.device) -> dict:
    return {
        endpoint: {
            decoder: evaluate_bundle(bundles[(endpoint, decoder)], segments,
                                     labels[endpoint], device)
            for decoder in DECODERS
        }
        for endpoint in ENDPOINTS
    }


def evaluate_subject(source_root: Path, experiment_root: Path, subject: int,
                     device: torch.device,
                     fixed_alphas: dict[str, float] | None = None) -> dict:
    sys.path.insert(0, str(source_root))
    project_root = experiment_root.parents[1]
    sys.path.insert(0, str(project_root))
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache

    raw_v, labels_v = load_subject(source_root, "V", subject)
    raw_a, labels_a = load_subject(source_root, "A", subject)
    probe = (slice(None), slice(None), slice(None), slice(0, 16))
    if not np.array_equal(raw_v[probe], raw_a[probe]):
        raise RuntimeError("V/A waveform copies differ on audit probe")
    raw_cont = segments_to_continuous(raw_v)
    clean_segments = clean_filter(raw_v)
    clean_cont = segments_to_continuous(clean_segments)
    labels = {"V": labels_v, "A": labels_a}
    bundles = {
        (endpoint, decoder): load_model_bundle(
            source_root, experiment_root, endpoint, decoder, subject, device)
        for endpoint in ENDPOINTS for decoder in DECODERS
    }
    manifest_path = experiment_root / "eval_manifests" / f"sub{subject:02d}.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "status": "running", "subject": subject,
            "clean": evaluate_condition(bundles, labels, clean_segments, device),
            "cells": {},
        }
        atomic_json(manifest_path, manifest)

    injector = NoiseInjectorV2(
        sfreq=128.0, seed=stable_seed(MASTER_SEED, subject, "injector"),
        artifact_partition="test", split_seed=1, channel_names=list(CHANNELS))
    for noise in NOISES:
        alphas = ALPHAS if fixed_alphas is None else (fixed_alphas[noise],)
        injected = injector.inject_dB(
            raw_cont, noise, snr_db=list(SNRS),
            seed=stable_seed(MASTER_SEED, subject, noise))
        if not np.allclose(injected["clean"][:40], clean_cont,
                           rtol=2e-5, atol=2e-5):
            raise RuntimeError(f"injector clean mismatch for {noise}")
        for snr_index, snr in enumerate(SNRS):
            noisy = injected["noisy"][snr_index * 40:(snr_index + 1) * 40]
            noisy_segments = continuous_to_segments(noisy)
            noisy_metrics = evaluate_condition(bundles, labels, noisy_segments, device)
            for denoiser in DENOISERS:
                cell_prefix = f"{denoiser}|{noise}|{snr:g}"
                if cell_prefix in manifest["cells"]:
                    print(f"[eval] skip existing sub{subject} {cell_prefix}", flush=True)
                    continue
                denoised = denoise_overlap_add(
                    noisy, denoiser, noise, task_name="", use_finetuned=False,
                    device=str(device), window_size=512, hop_size=256,
                    trial_batch_size=8)
                if denoised.dtype != np.float32 or not np.isfinite(denoised).all():
                    raise RuntimeError(f"invalid denoised array {cell_prefix}")
                alpha_metrics = {}
                for alpha in alphas:
                    processed = noisy + np.float32(alpha) * (denoised - noisy)
                    alpha_metrics[f"{alpha:g}"] = evaluate_condition(
                        bundles, labels, continuous_to_segments(processed), device)
                manifest["cells"][cell_prefix] = {
                    "noise": noise, "snr_db": snr, "denoiser": denoiser,
                    "alpha_mode": "development_screen" if fixed_alphas is None else "development_locked",
                    "noisy": noisy_metrics, "alphas": alpha_metrics,
                }
                atomic_json(manifest_path, manifest)
                print(f"[eval] sub{subject} {cell_prefix} complete", flush=True)
                clear_cache()
                gc.collect()
                torch.cuda.empty_cache()
        del injected
        gc.collect()
    manifest["status"] = "complete"
    manifest["completed_at_unix"] = time.time()
    atomic_json(manifest_path, manifest)
    print(f"[eval] sub{subject} COMPLETE", flush=True)
    return manifest


def mean(values):
    return float(np.mean(list(values)))


def analyze_development(experiment_root: Path, subjects) -> dict:
    manifests = []
    for subject in subjects:
        path = experiment_root / "eval_manifests" / f"sub{subject:02d}.json"
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj.get("status") != "complete":
            raise RuntimeError(f"incomplete evaluation {path}")
        manifests.append(obj)

    alpha_by_noise = {}
    alpha_screen = {}
    for noise in NOISES:
        candidates = []
        for alpha in ALPHAS:
            subject_values = {}
            for manifest in manifests:
                recoveries = []
                for cell in manifest["cells"].values():
                    if cell["noise"] != noise:
                        continue
                    for endpoint in ENDPOINTS:
                        for decoder in DECODERS:
                            noisy = cell["noisy"][endpoint][decoder]["macro_f1"]
                            processed = cell["alphas"][f"{alpha:g}"][endpoint][decoder]["macro_f1"]
                            recoveries.append(processed - noisy)
                subject_values[str(manifest["subject"])] = mean(recoveries)
            candidates.append({
                "alpha": alpha, "mean_recovery": mean(subject_values.values()),
                "positive_subjects": sum(value > 0 for value in subject_values.values()),
                "subject_values": subject_values,
            })
        chosen = max(candidates, key=lambda row: (row["mean_recovery"], -row["alpha"]))
        alpha_by_noise[noise] = chosen["alpha"]
        alpha_screen[noise] = candidates

    families = {}
    for endpoint in ENDPOINTS:
        for decoder in DECODERS:
            key = f"{endpoint}|{decoder}"
            subject_rows = {}
            denoiser_values = {denoiser: [] for denoiser in DENOISERS}
            for manifest in manifests:
                clean = manifest["clean"][endpoint][decoder]["macro_f1"]
                degradation_values, recovery_values = [], []
                per_denoiser = {denoiser: [] for denoiser in DENOISERS}
                for cell in manifest["cells"].values():
                    alpha = alpha_by_noise[cell["noise"]]
                    noisy = cell["noisy"][endpoint][decoder]["macro_f1"]
                    processed = cell["alphas"][f"{alpha:g}"][endpoint][decoder]["macro_f1"]
                    degradation_values.append(clean - noisy)
                    recovery_values.append(processed - noisy)
                    per_denoiser[cell["denoiser"]].append(processed - noisy)
                subject_rows[str(manifest["subject"])] = {
                    "clean": clean,
                    "degradation": mean(degradation_values),
                    "recovery": mean(recovery_values),
                    "denoiser_recovery": {
                        denoiser: mean(values) for denoiser, values in per_denoiser.items()
                    },
                }
                for denoiser, values in per_denoiser.items():
                    denoiser_values[denoiser].append(mean(values))
            clean_mean = mean(row["clean"] for row in subject_rows.values())
            degradation_mean = mean(row["degradation"] for row in subject_rows.values())
            recovery_mean = mean(row["recovery"] for row in subject_rows.values())
            denoiser_recovery = {
                denoiser: mean(values) for denoiser, values in denoiser_values.items()
            }
            positive_subjects = sum(row["recovery"] > 0 for row in subject_rows.values())
            positive_denoisers = sum(value > 0 for value in denoiser_recovery.values())
            passed = (clean_mean >= 0.55 and degradation_mean >= 0.03 and
                      recovery_mean >= 0.015 and positive_subjects >= 3 and
                      positive_denoisers >= 2)
            families[key] = {
                "endpoint": endpoint, "decoder": decoder,
                "mean_clean": clean_mean,
                "mean_degradation": degradation_mean,
                "mean_recovery": recovery_mean,
                "positive_subjects": positive_subjects,
                "n_subjects": len(subject_rows),
                "positive_denoisers": positive_denoisers,
                "denoiser_recovery": denoiser_recovery,
                "subject_rows": subject_rows,
                "development_gate_pass": passed,
            }
    passed = [row for row in families.values() if row["development_gate_pass"]]
    endpoint_coverage = {row["endpoint"] for row in passed}
    decoder_coverage = {row["decoder"] for row in passed}
    task_pass = (len(passed) >= 3 and endpoint_coverage == set(ENDPOINTS) and
                 decoder_coverage == set(DECODERS))
    payload = {
        "protocol_id": "emotion_deap_v1_20260926",
        "development_only": True,
        "subjects": list(subjects),
        "primary_rule": "one alpha per artifact shared across endpoints, decoders, SNRs and denoisers",
        "alpha_by_noise": alpha_by_noise,
        "alpha_screen": alpha_screen,
        "families": families,
        "task_level_development_gate_pass": task_pass,
        "confirmation_enabled": task_pass,
    }
    out = experiment_root / "analysis_dev"
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "summary.json", payload)
    lines = [
        "# DEAP emotion benchmark development screen", "",
        "Independent unit: subject; development only.", "",
        "Selected residual strength per artifact (shared across V/A and both decoders): "
        + ", ".join(f"{noise}={alpha_by_noise[noise]:g}" for noise in NOISES),
        "", "| Endpoint | Decoder | Clean | Degradation | Recovery | Positive subjects | Positive denoisers | Gate |",
        "|---|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for key in ("V|TSception", "V|DeepConvNet", "A|TSception", "A|DeepConvNet"):
        row = families[key]
        lines.append(
            f"| {row['endpoint']} | {row['decoder']} | {row['mean_clean']:.4f} | "
            f"{row['mean_degradation']:.4f} | {row['mean_recovery']:.4f} | "
            f"{row['positive_subjects']}/{row['n_subjects']} | "
            f"{row['positive_denoisers']}/3 | "
            f"{'PASS' if row['development_gate_pass'] else 'FAIL'} |")
    lines.extend(["", f"Task-level gate: {'PASS' if task_pass else 'FAIL'}", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return payload


def bootstrap_mean_ci(values, seed: int, n_resamples: int = 20000) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_resamples, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def signed_rank_p(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    if np.allclose(values, 0.0):
        return 1.0
    return float(wilcoxon(values, alternative="two-sided", zero_method="wilcox").pvalue)


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    adjusted = {}
    running = 0.0
    total = len(ordered)
    for rank, key in enumerate(ordered):
        running = max(running, min(1.0, (total - rank) * p_values[key]))
        adjusted[key] = running
    return adjusted


def analyze_confirmation(experiment_root: Path, subjects) -> dict:
    dev = json.loads((experiment_root / "analysis_dev" / "summary.json").read_text(
        encoding="utf-8"))
    if not dev.get("task_level_development_gate_pass"):
        raise RuntimeError("development gate did not authorize confirmation")
    alpha_by_noise = {noise: float(dev["alpha_by_noise"][noise]) for noise in NOISES}
    manifests = []
    for subject in subjects:
        path = experiment_root / "eval_manifests" / f"sub{subject:02d}.json"
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj.get("status") != "complete":
            raise RuntimeError(f"incomplete confirmation evaluation {path}")
        manifests.append(obj)

    families = {}
    raw_recovery_p = {}
    for endpoint in ENDPOINTS:
        for decoder in DECODERS:
            key = f"{endpoint}|{decoder}"
            subject_rows = {}
            denoiser_values = {denoiser: [] for denoiser in DENOISERS}
            for manifest in manifests:
                clean = manifest["clean"][endpoint][decoder]["macro_f1"]
                degradation_values, recovery_values = [], []
                per_denoiser = {denoiser: [] for denoiser in DENOISERS}
                for cell in manifest["cells"].values():
                    alpha = alpha_by_noise[cell["noise"]]
                    alpha_key = f"{alpha:g}"
                    if alpha_key not in cell["alphas"]:
                        raise RuntimeError(
                            f"missing locked alpha {alpha_key} for {cell['noise']} "
                            f"in subject {manifest['subject']}")
                    noisy = cell["noisy"][endpoint][decoder]["macro_f1"]
                    processed = cell["alphas"][alpha_key][endpoint][decoder]["macro_f1"]
                    degradation_values.append(clean - noisy)
                    recovery_values.append(processed - noisy)
                    per_denoiser[cell["denoiser"]].append(processed - noisy)
                row = {
                    "clean": clean,
                    "degradation": mean(degradation_values),
                    "recovery": mean(recovery_values),
                    "denoiser_recovery": {
                        denoiser: mean(values) for denoiser, values in per_denoiser.items()
                    },
                }
                subject_rows[str(manifest["subject"])] = row
                for denoiser, values in per_denoiser.items():
                    denoiser_values[denoiser].append(mean(values))
            degradation = [row["degradation"] for row in subject_rows.values()]
            recovery = [row["recovery"] for row in subject_rows.values()]
            denoiser_recovery = {
                denoiser: mean(values) for denoiser, values in denoiser_values.items()
            }
            raw_recovery_p[key] = signed_rank_p(recovery)
            families[key] = {
                "endpoint": endpoint,
                "decoder": decoder,
                "mean_clean": mean(row["clean"] for row in subject_rows.values()),
                "mean_degradation": mean(degradation),
                "degradation_bootstrap_ci95": bootstrap_mean_ci(
                    degradation, stable_seed(MASTER_SEED, key, "degradation")),
                "degradation_wilcoxon_p": signed_rank_p(degradation),
                "mean_recovery": mean(recovery),
                "recovery_bootstrap_ci95": bootstrap_mean_ci(
                    recovery, stable_seed(MASTER_SEED, key, "recovery")),
                "recovery_wilcoxon_p_raw": raw_recovery_p[key],
                "positive_subjects": sum(value > 0 for value in recovery),
                "n_subjects": len(subject_rows),
                "positive_denoisers": sum(value > 0 for value in denoiser_recovery.values()),
                "denoiser_recovery": denoiser_recovery,
                "subject_rows": subject_rows,
            }

    adjusted = holm_adjust(raw_recovery_p)
    for key, row in families.items():
        row["recovery_wilcoxon_p_holm"] = adjusted[key]
        row["degradation_requirement_pass"] = bool(
            row["mean_degradation"] >= 0.03 and row["degradation_bootstrap_ci95"][0] > 0)
        row["recovery_requirement_pass"] = bool(
            row["mean_recovery"] >= 0.015 and
            row["recovery_bootstrap_ci95"][0] > 0 and
            row["recovery_wilcoxon_p_holm"] < 0.05 and
            row["positive_subjects"] >= 20 and
            row["positive_denoisers"] >= 2)
        row["confirmation_pass"] = bool(
            row["degradation_requirement_pass"] and row["recovery_requirement_pass"])

    payload = {
        "protocol_id": "emotion_deap_v1_20260926",
        "confirmation": True,
        "subjects": list(subjects),
        "alpha_by_noise_locked_from_development": alpha_by_noise,
        "bootstrap_resamples": 20000,
        "families": families,
        "passed_families": sum(row["confirmation_pass"] for row in families.values()),
        "all_four_families_pass": all(row["confirmation_pass"] for row in families.values()),
    }
    out = experiment_root / "analysis_confirmation"
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "summary.json", payload)
    lines = [
        "# DEAP emotion benchmark confirmation", "",
        "Independent unit: subject; all residual strengths were frozen on development subjects.", "",
        "| Endpoint | Decoder | Clean | Degradation [95% CI] | Recovery [95% CI] | Holm p | Positive subjects | Positive denoisers | Pass |",
        "|---|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for key in ("V|TSception", "V|DeepConvNet", "A|TSception", "A|DeepConvNet"):
        row = families[key]
        dci, rci = row["degradation_bootstrap_ci95"], row["recovery_bootstrap_ci95"]
        lines.append(
            f"| {row['endpoint']} | {row['decoder']} | {row['mean_clean']:.4f} | "
            f"{row['mean_degradation']:.4f} [{dci[0]:.4f}, {dci[1]:.4f}] | "
            f"{row['mean_recovery']:.4f} [{rci[0]:.4f}, {rci[1]:.4f}] | "
            f"{row['recovery_wilcoxon_p_holm']:.4g} | "
            f"{row['positive_subjects']}/{row['n_subjects']} | "
            f"{row['positive_denoisers']}/3 | "
            f"{'PASS' if row['confirmation_pass'] else 'FAIL'} |")
    lines.extend(["", f"Passed families: {payload['passed_families']}/4", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return payload


def smoke_test(source_root: Path, experiment_root: Path,
               device: torch.device) -> None:
    project_root = experiment_root.parents[1]
    sys.path.insert(0, str(project_root))
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache

    raw_v, labels_v = load_subject(source_root, "V", DEV_SUBJECTS[0])
    raw_a, labels_a = load_subject(source_root, "A", DEV_SUBJECTS[0])
    if raw_v.shape != raw_a.shape or labels_v.shape != labels_a.shape:
        raise RuntimeError("V/A source contract mismatch")
    clean = clean_filter(raw_v)
    for decoder in DECODERS:
        model = make_model(source_root, decoder).to(device).eval()
        logits = logits_for_trials(model, clean[:2], device)
        if logits.shape != (2, 15, 2) or not np.isfinite(logits).all():
            raise RuntimeError(f"invalid {decoder} smoke logits: {logits.shape}")
        del model
        torch.cuda.empty_cache()

    injector = NoiseInjectorV2(
        sfreq=128.0, seed=MASTER_SEED, artifact_partition="test",
        split_seed=1, channel_names=list(CHANNELS))
    clean_one = segments_to_continuous(clean[:1])[:, :, :512]
    injected = injector.inject_dB(clean_one, "EOG", snr_db=[-5.0],
                                  seed=MASTER_SEED)
    for denoiser in DENOISERS:
        restored = denoise_overlap_add(
            injected["noisy"], denoiser, "EOG", task_name="",
            use_finetuned=False, device=str(device), window_size=512,
            hop_size=256, trial_batch_size=1)
        if restored.shape != clean_one.shape or restored.dtype != np.float32 or \
                not np.isfinite(restored).all():
            raise RuntimeError(f"invalid {denoiser} smoke output")
        clear_cache()
        torch.cuda.empty_cache()
    print("[smoke] DEAP source, both decoders, injector and three denoisers OK",
          flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["smoke", "train", "eval", "analyze", "analyze-confirmation"], required=True)
    parser.add_argument("--source-root", type=Path,
                        default=Path("/data2/ylhan2025/10_TSception-main/train_decode"))
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(DEV_SUBJECTS))
    parser.add_argument("--endpoint", choices=ENDPOINTS)
    parser.add_argument("--decoder", choices=DECODERS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fixed-alpha-from", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    seed_all(MASTER_SEED)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.stage == "smoke":
        smoke_test(args.source_root, args.experiment_root, device)
    elif args.stage == "train":
        if args.endpoint is None or args.decoder is None:
            raise SystemExit("--stage train requires --endpoint and --decoder")
        for subject in args.subjects:
            train_subject(args.source_root, args.experiment_root, args.endpoint,
                          args.decoder, subject, device)
    elif args.stage == "eval":
        fixed_alphas = None
        if args.fixed_alpha_from is not None:
            alpha_payload = json.loads(args.fixed_alpha_from.read_text(encoding="utf-8"))
            fixed_alphas = {
                noise: float(alpha_payload["alpha_by_noise"][noise]) for noise in NOISES
            }
            if any(value not in ALPHAS for value in fixed_alphas.values()):
                raise RuntimeError(f"invalid fixed residual strengths: {fixed_alphas}")
        for subject in args.subjects:
            evaluate_subject(args.source_root, args.experiment_root, subject, device,
                             fixed_alphas=fixed_alphas)
    elif args.stage == "analyze":
        analyze_development(args.experiment_root, args.subjects)
    else:
        analyze_confirmation(args.experiment_root, args.subjects)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
