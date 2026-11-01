#!/usr/bin/env python3
"""DEAP v2 development screen: noise-augmented and denoiser-aware decoders."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from copy import deepcopy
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
DECODERS = ("TSception", "DeepConvNet")
NOISES = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 5.0)
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


def load_base(base_code: Path):
    sys.path.insert(0, str(base_code))
    import run_emotion_deap_v1 as base
    return base


def lane_tag(protocol: str, denoiser: str | None) -> str:
    return "shared" if protocol == "noise_augmented" else str(denoiser)


def checkpoint_path(root: Path, protocol: str, denoiser: str | None,
                    endpoint: str, decoder: str, subject: int, fold: int) -> Path:
    return (root / "models" / protocol / lane_tag(protocol, denoiser) /
            endpoint / decoder / f"sub{subject:02d}" / f"fold{fold}.pt")


def manifest_path(root: Path, protocol: str, denoiser: str | None,
                  subject: int) -> Path:
    return (root / "eval_manifests" / protocol / lane_tag(protocol, denoiser) /
            f"sub{subject:02d}.json")


def alpha_manifest_path(root: Path, protocol: str, denoiser: str | None,
                        subject: int) -> Path:
    return (root / "eval_alpha_manifests" / protocol /
            lane_tag(protocol, denoiser) / f"sub{subject:02d}.json")


def build_assignment(base, subject: int) -> dict[int, tuple[str, float]]:
    rng = np.random.default_rng(base.stable_seed(MASTER_SEED, "v2_mix", subject))
    perm = rng.permutation(40)
    variant_trials = perm[:20]
    conditions = list(product(NOISES, SNRS))
    repeated = [conditions[i % len(conditions)] for i in range(len(variant_trials))]
    rng.shuffle(repeated)
    return {int(trial): (str(noise), float(snr))
            for trial, (noise, snr) in zip(variant_trials, repeated)}


def make_training_mix(base, source_root: Path, experiment_root: Path,
                      subject: int, protocol: str, denoiser: str | None,
                      device: torch.device):
    project_root = experiment_root.parents[1]
    sys.path.insert(0, str(project_root))
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache

    raw, _ = base.load_subject(source_root, "V", subject)
    clean_segments = base.clean_filter(raw)
    clean_cont = base.segments_to_continuous(clean_segments)
    raw_cont = base.segments_to_continuous(raw)
    mixed_cont = clean_cont.copy()
    assignment = build_assignment(base, subject)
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
            if len(indices) == 0:
                continue
            start = snr_index * 40
            noisy = injected["noisy"][start:start + 40][indices]
            if protocol == "noise_augmented":
                mixed_cont[indices] = noisy
            else:
                restored = denoise_overlap_add(
                    noisy, str(denoiser), noise, task_name="",
                    use_finetuned=False, device=str(device), window_size=512,
                    hop_size=256, trial_batch_size=min(8, len(indices)))
                if restored.dtype != np.float32 or not np.isfinite(restored).all():
                    raise RuntimeError(
                        f"invalid training denoised array {denoiser}/{noise}/{snr}")
                mixed_cont[indices] = restored
                clear_cache()
                torch.cuda.empty_cache()
        del injected
        gc.collect()
    mixed = base.continuous_to_segments(mixed_cont)
    return clean_segments, mixed, {
        str(trial): {"noise": noise, "snr_db": snr}
        for trial, (noise, snr) in sorted(assignment.items())
    }


def train_fold(base, source_root: Path, experiment_root: Path, protocol: str,
               denoiser: str | None, endpoint: str, decoder: str, subject: int,
               fold: int, train_idx: np.ndarray, val_idx: np.ndarray,
               test_idx: np.ndarray, clean: np.ndarray, mixed: np.ndarray,
               labels: np.ndarray, device: torch.device) -> dict:
    seed = base.stable_seed(
        MASTER_SEED, "v2", protocol, denoiser or "shared", endpoint, decoder,
        subject, fold)
    base.seed_all(seed)
    hp = base.hyperparameters(decoder)
    model = base.make_model(source_root, decoder).to(device)
    train_x = base.window_global_z(mixed[train_idx]).reshape(-1, 28, 512)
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
        mixed_val = base.evaluate_model(model, mixed[val_idx], labels[val_idx], device)
        score = 0.5 * (clean_val["macro_f1"] + mixed_val["macro_f1"])
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / max(batches, 1),
            "clean_val_macro_f1": clean_val["macro_f1"],
            "variant_val_macro_f1": mixed_val["macro_f1"],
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
        raise RuntimeError("v2 training produced no best state")
    payload = {
        "protocol_id": "emotion_deap_v2_denoiser_aware_20260926",
        "protocol": protocol,
        "denoiser": denoiser,
        "endpoint": endpoint,
        "decoder": decoder,
        "subject": subject,
        "fold": fold,
        "seed": seed,
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "hyperparameters": hp,
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "history": history,
        "state_dict": best_state,
    }
    path = checkpoint_path(
        experiment_root, protocol, denoiser, endpoint, decoder, subject, fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)
    del model
    torch.cuda.empty_cache()
    return {key: value for key, value in payload.items()
            if key not in {"history", "state_dict"}}


def train_subject(base, source_root: Path, experiment_root: Path, subject: int,
                  protocol: str, denoiser: str | None,
                  device: torch.device) -> dict:
    clean, mixed, assignment = make_training_mix(
        base, source_root, experiment_root, subject, protocol, denoiser, device)
    result = {
        "status": "running",
        "subject": subject,
        "protocol": protocol,
        "denoiser": denoiser,
        "training_variant_assignment": assignment,
        "families": {},
    }
    train_manifest = (experiment_root / "train_manifests" / protocol /
                      lane_tag(protocol, denoiser) / f"sub{subject:02d}.json")
    for endpoint in ENDPOINTS:
        _, labels = base.load_subject(source_root, endpoint, subject)
        skf = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=MASTER_SEED + subject)
        for decoder in DECODERS:
            family = f"{endpoint}|{decoder}"
            folds = []
            for fold, (trainval_idx, test_idx) in enumerate(
                    skf.split(np.zeros(40), labels)):
                train_idx, val_idx = train_test_split(
                    trainval_idx, test_size=0.2,
                    stratify=labels[trainval_idx],
                    random_state=base.stable_seed(
                        MASTER_SEED, endpoint, subject, fold, "val"),
                )
                path = checkpoint_path(
                    experiment_root, protocol, denoiser, endpoint, decoder,
                    subject, fold)
                if path.exists():
                    saved = torch.load(path, map_location="cpu", weights_only=False)
                    fold_result = {key: value for key, value in saved.items()
                                   if key not in {"history", "state_dict"}}
                    print(f"[train] skip {protocol}/{lane_tag(protocol, denoiser)}/"
                          f"{family}/sub{subject}/fold{fold}", flush=True)
                else:
                    fold_result = train_fold(
                        base, source_root, experiment_root, protocol, denoiser,
                        endpoint, decoder, subject, fold, train_idx, val_idx,
                        test_idx, clean, mixed, labels, device)
                    print(f"[train] {protocol}/{lane_tag(protocol, denoiser)}/"
                          f"{family}/sub{subject}/fold{fold} "
                          f"epoch={fold_result['best_epoch']} "
                          f"score={fold_result['best_selection_score']:.4f}",
                          flush=True)
                folds.append(fold_result)
            result["families"][family] = folds
            base.atomic_json(train_manifest, result)
    result["status"] = "complete"
    base.atomic_json(train_manifest, result)
    return result


def load_bundle(base, source_root: Path, experiment_root: Path, protocol: str,
                denoiser: str | None, endpoint: str, decoder: str, subject: int,
                device: torch.device):
    bundle = []
    for fold in range(5):
        saved = torch.load(
            checkpoint_path(experiment_root, protocol, denoiser, endpoint,
                            decoder, subject, fold),
            map_location="cpu", weights_only=False)
        model = base.make_model(source_root, decoder).to(device)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        bundle.append((np.asarray(saved["test_idx"], dtype=np.int64), model))
    return bundle


def evaluate_subject(base, source_root: Path, experiment_root: Path, subject: int,
                     protocol: str, denoiser: str | None,
                     device: torch.device) -> dict:
    project_root = experiment_root.parents[1]
    sys.path.insert(0, str(project_root))
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache

    raw_v, labels_v = base.load_subject(source_root, "V", subject)
    raw_a, labels_a = base.load_subject(source_root, "A", subject)
    if not np.array_equal(raw_v[..., :16], raw_a[..., :16]):
        raise RuntimeError("V/A waveform copies differ")
    raw_cont = base.segments_to_continuous(raw_v)
    clean_segments = base.clean_filter(raw_v)
    clean_cont = base.segments_to_continuous(clean_segments)
    labels = {"V": labels_v, "A": labels_a}
    bundles = {
        (endpoint, decoder): load_bundle(
            base, source_root, experiment_root, protocol, denoiser,
            endpoint, decoder, subject, device)
        for endpoint in ENDPOINTS for decoder in DECODERS
    }

    def evaluate_condition(segments):
        return {
            endpoint: {
                decoder: base.evaluate_bundle(
                    bundles[(endpoint, decoder)], segments, labels[endpoint], device)
                for decoder in DECODERS
            }
            for endpoint in ENDPOINTS
        }

    path = manifest_path(experiment_root, protocol, denoiser, subject)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "status": "running",
            "subject": subject,
            "protocol": protocol,
            "denoiser_lane": denoiser,
            "clean": evaluate_condition(clean_segments),
            "cells": {},
        }
        base.atomic_json(path, manifest)
    targets = DENOISERS if protocol == "noise_augmented" else (str(denoiser),)
    injector = NoiseInjectorV2(
        sfreq=128.0,
        seed=base.stable_seed(MASTER_SEED, "v2_test_injector", subject),
        artifact_partition="test", split_seed=1,
        channel_names=list(base.CHANNELS),
    )
    for noise in NOISES:
        injected = injector.inject_dB(
            raw_cont, noise, snr_db=list(SNRS),
            seed=base.stable_seed(MASTER_SEED, subject, noise))
        if not np.allclose(injected["clean"][:40], clean_cont,
                           rtol=2e-5, atol=2e-5):
            raise RuntimeError(f"test injector clean mismatch for {noise}")
        for snr_index, snr in enumerate(SNRS):
            noisy = injected["noisy"][snr_index * 40:(snr_index + 1) * 40]
            noisy_metrics = evaluate_condition(base.continuous_to_segments(noisy))
            for target in targets:
                key = f"{target}|{noise}|{snr:g}"
                if key in manifest["cells"]:
                    print(f"[eval] skip {protocol}/{lane_tag(protocol, denoiser)}/"
                          f"sub{subject}/{key}", flush=True)
                    continue
                restored = denoise_overlap_add(
                    noisy, target, noise, task_name="", use_finetuned=False,
                    device=str(device), window_size=512, hop_size=256,
                    trial_batch_size=8)
                denoised_metrics = evaluate_condition(
                    base.continuous_to_segments(restored))
                manifest["cells"][key] = {
                    "denoiser": target,
                    "noise": noise,
                    "snr_db": snr,
                    "noisy": noisy_metrics,
                    "denoised": denoised_metrics,
                }
                base.atomic_json(path, manifest)
                print(f"[eval] {protocol}/{lane_tag(protocol, denoiser)}/"
                      f"sub{subject}/{key}", flush=True)
                clear_cache()
                gc.collect()
                torch.cuda.empty_cache()
        del injected
    manifest["status"] = "complete"
    base.atomic_json(path, manifest)
    print(f"[eval] COMPLETE {protocol}/{lane_tag(protocol, denoiser)}/"
          f"sub{subject}", flush=True)
    return manifest


def evaluate_alpha_subject(base, source_root: Path, experiment_root: Path,
                           subject: int, protocol: str, denoiser: str | None,
                           device: torch.device) -> dict:
    project_root = experiment_root.parents[1]
    sys.path.insert(0, str(project_root))
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache

    raw_v, labels_v = base.load_subject(source_root, "V", subject)
    raw_a, labels_a = base.load_subject(source_root, "A", subject)
    raw_cont = base.segments_to_continuous(raw_v)
    clean_segments = base.clean_filter(raw_v)
    clean_cont = base.segments_to_continuous(clean_segments)
    labels = {"V": labels_v, "A": labels_a}
    bundles = {
        (endpoint, decoder): load_bundle(
            base, source_root, experiment_root, protocol, denoiser,
            endpoint, decoder, subject, device)
        for endpoint in ENDPOINTS for decoder in DECODERS
    }

    def evaluate_condition(segments):
        return {
            endpoint: {
                decoder: base.evaluate_bundle(
                    bundles[(endpoint, decoder)], segments, labels[endpoint], device)
                for decoder in DECODERS
            }
            for endpoint in ENDPOINTS
        }

    path = alpha_manifest_path(experiment_root, protocol, denoiser, subject)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "status": "running",
            "subject": subject,
            "protocol": protocol,
            "denoiser_lane": denoiser,
            "alphas": list(ALPHAS),
            "clean": evaluate_condition(clean_segments),
            "cells": {},
        }
        base.atomic_json(path, manifest)
    targets = DENOISERS if protocol == "noise_augmented" else (str(denoiser),)
    injector = NoiseInjectorV2(
        sfreq=128.0,
        seed=base.stable_seed(MASTER_SEED, "v2_test_injector", subject),
        artifact_partition="test", split_seed=1,
        channel_names=list(base.CHANNELS),
    )
    for noise in NOISES:
        injected = injector.inject_dB(
            raw_cont, noise, snr_db=list(SNRS),
            seed=base.stable_seed(MASTER_SEED, subject, noise))
        if not np.allclose(injected["clean"][:40], clean_cont,
                           rtol=2e-5, atol=2e-5):
            raise RuntimeError(f"alpha injector clean mismatch for {noise}")
        for snr_index, snr in enumerate(SNRS):
            noisy = injected["noisy"][snr_index * 40:(snr_index + 1) * 40]
            noisy_metrics = evaluate_condition(base.continuous_to_segments(noisy))
            for target in targets:
                key = f"{target}|{noise}|{snr:g}"
                if key in manifest["cells"]:
                    print(f"[alpha] skip {protocol}/{lane_tag(protocol, denoiser)}/"
                          f"sub{subject}/{key}", flush=True)
                    continue
                restored = denoise_overlap_add(
                    noisy, target, noise, task_name="", use_finetuned=False,
                    device=str(device), window_size=512, hop_size=256,
                    trial_batch_size=8)
                alpha_metrics = {}
                for alpha in ALPHAS:
                    processed = noisy + np.float32(alpha) * (restored - noisy)
                    alpha_metrics[f"{alpha:g}"] = evaluate_condition(
                        base.continuous_to_segments(processed))
                manifest["cells"][key] = {
                    "denoiser": target,
                    "noise": noise,
                    "snr_db": snr,
                    "noisy": noisy_metrics,
                    "alpha_metrics": alpha_metrics,
                }
                base.atomic_json(path, manifest)
                print(f"[alpha] {protocol}/{lane_tag(protocol, denoiser)}/"
                      f"sub{subject}/{key}", flush=True)
                clear_cache()
                gc.collect()
                torch.cuda.empty_cache()
        del injected
    manifest["status"] = "complete"
    base.atomic_json(path, manifest)
    print(f"[alpha] COMPLETE {protocol}/{lane_tag(protocol, denoiser)}/"
          f"sub{subject}", flush=True)
    return manifest


def average(values) -> float:
    return float(np.mean(list(values)))


def analyze_development(base, experiment_root: Path, subjects) -> dict:
    protocols = {}
    for protocol in ("noise_augmented", "denoiser_aware"):
        lanes = (None,) if protocol == "noise_augmented" else DENOISERS
        lane_manifests = {}
        for subject in subjects:
            for denoiser in lanes:
                path = manifest_path(experiment_root, protocol, denoiser, subject)
                obj = json.loads(path.read_text(encoding="utf-8"))
                if obj.get("status") != "complete":
                    raise RuntimeError(f"incomplete v2 manifest {path}")
                lane_manifests[(subject, denoiser)] = obj

        families = {}
        for endpoint in ENDPOINTS:
            for decoder in DECODERS:
                key = f"{endpoint}|{decoder}"
                subject_rows = {}
                denoiser_pool = {den: [] for den in DENOISERS}
                for subject in subjects:
                    clean_values, degradation, recovery = [], [], []
                    per_denoiser = {den: [] for den in DENOISERS}
                    for lane in lanes:
                        manifest = lane_manifests[(subject, lane)]
                        clean = manifest["clean"][endpoint][decoder]["macro_f1"]
                        clean_values.append(clean)
                        for cell in manifest["cells"].values():
                            noisy = cell["noisy"][endpoint][decoder]["macro_f1"]
                            denoised = cell["denoised"][endpoint][decoder]["macro_f1"]
                            degradation.append(clean - noisy)
                            recovery.append(denoised - noisy)
                            per_denoiser[cell["denoiser"]].append(denoised - noisy)
                    den_values = {
                        den: average(values) for den, values in per_denoiser.items()
                    }
                    for den, value in den_values.items():
                        denoiser_pool[den].append(value)
                    subject_rows[str(subject)] = {
                        "clean": average(clean_values),
                        "degradation": average(degradation),
                        "recovery": average(recovery),
                        "denoiser_recovery": den_values,
                    }
                denoiser_recovery = {
                    den: average(values) for den, values in denoiser_pool.items()
                }
                mean_clean = average(row["clean"] for row in subject_rows.values())
                mean_degradation = average(
                    row["degradation"] for row in subject_rows.values())
                mean_recovery = average(row["recovery"] for row in subject_rows.values())
                positive_subjects = sum(
                    row["recovery"] > 0 for row in subject_rows.values())
                positive_denoisers = sum(value > 0 for value in denoiser_recovery.values())
                passed = bool(
                    mean_clean >= 0.55 and mean_degradation >= 0.03 and
                    mean_recovery >= 0.015 and positive_subjects >= 3 and
                    positive_denoisers >= 2)
                families[key] = {
                    "endpoint": endpoint,
                    "decoder": decoder,
                    "mean_clean": mean_clean,
                    "mean_degradation": mean_degradation,
                    "mean_recovery": mean_recovery,
                    "positive_subjects": positive_subjects,
                    "n_subjects": len(subjects),
                    "positive_denoisers": positive_denoisers,
                    "denoiser_recovery": denoiser_recovery,
                    "subject_rows": subject_rows,
                    "development_gate_pass": passed,
                }
        passed = [row for row in families.values() if row["development_gate_pass"]]
        task_pass = bool(
            len(passed) >= 3 and
            {row["endpoint"] for row in passed} == set(ENDPOINTS) and
            {row["decoder"] for row in passed} == set(DECODERS))
        protocols[protocol] = {
            "families": families,
            "passed_families": len(passed),
            "task_level_development_gate_pass": task_pass,
            "mean_recovery_across_families": average(
                row["mean_recovery"] for row in families.values()),
        }

    eligible = [name for name, row in protocols.items()
                if row["task_level_development_gate_pass"]]
    selected = None
    if eligible:
        selected = max(
            eligible,
            key=lambda name: (protocols[name]["passed_families"],
                              protocols[name]["mean_recovery_across_families"]),
        )
    payload = {
        "protocol_id": "emotion_deap_v2_denoiser_aware_20260926",
        "development_only": True,
        "subjects": list(subjects),
        "residual_alpha": 1.0,
        "protocols": protocols,
        "selected_protocol_for_method_gate": selected,
        "method_gate_enabled": selected is not None,
    }
    out = experiment_root / "analysis_dev"
    out.mkdir(parents=True, exist_ok=True)
    base.atomic_json(out / "summary.json", payload)
    lines = [
        "# DEAP v2 denoiser-aware development screen", "",
        "All results are development-only; residual alpha is fixed at 1.0.", "",
        "| Protocol | Endpoint | Decoder | Clean | Degradation | Recovery | Positive subjects | Positive denoisers | Pass |",
        "|---|---|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for protocol in ("noise_augmented", "denoiser_aware"):
        for key in ("V|TSception", "V|DeepConvNet", "A|TSception", "A|DeepConvNet"):
            row = protocols[protocol]["families"][key]
            lines.append(
                f"| {protocol} | {row['endpoint']} | {row['decoder']} | "
                f"{row['mean_clean']:.4f} | {row['mean_degradation']:.4f} | "
                f"{row['mean_recovery']:.4f} | "
                f"{row['positive_subjects']}/{row['n_subjects']} | "
                f"{row['positive_denoisers']}/3 | "
                f"{'PASS' if row['development_gate_pass'] else 'FAIL'} |")
    lines.extend(["", f"Selected for method gate: {selected or 'none'}", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return payload


def analyze_alpha_development(base, experiment_root: Path, subjects) -> dict:
    protocol_rows = {}
    for protocol in ("noise_augmented", "denoiser_aware"):
        lanes = (None,) if protocol == "noise_augmented" else DENOISERS
        manifests = {}
        for subject in subjects:
            for lane in lanes:
                path = alpha_manifest_path(experiment_root, protocol, lane, subject)
                obj = json.loads(path.read_text(encoding="utf-8"))
                if obj.get("status") != "complete":
                    raise RuntimeError(f"incomplete alpha manifest {path}")
                manifests[(subject, lane)] = obj

        alpha_by_noise, alpha_screen = {}, {}
        for noise in NOISES:
            candidates = []
            for alpha in ALPHAS:
                subject_values = {}
                for subject in subjects:
                    values = []
                    for lane in lanes:
                        manifest = manifests[(subject, lane)]
                        for cell in manifest["cells"].values():
                            if cell["noise"] != noise:
                                continue
                            for endpoint in ENDPOINTS:
                                for decoder in DECODERS:
                                    noisy = cell["noisy"][endpoint][decoder]["macro_f1"]
                                    processed = cell["alpha_metrics"][f"{alpha:g}"][endpoint][decoder]["macro_f1"]
                                    values.append(processed - noisy)
                    subject_values[str(subject)] = average(values)
                candidates.append({
                    "alpha": alpha,
                    "mean_recovery": average(subject_values.values()),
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
                denoiser_pool = {den: [] for den in DENOISERS}
                for subject in subjects:
                    clean_values, degradation, recovery = [], [], []
                    per_denoiser = {den: [] for den in DENOISERS}
                    for lane in lanes:
                        manifest = manifests[(subject, lane)]
                        clean = manifest["clean"][endpoint][decoder]["macro_f1"]
                        clean_values.append(clean)
                        for cell in manifest["cells"].values():
                            alpha = alpha_by_noise[cell["noise"]]
                            noisy = cell["noisy"][endpoint][decoder]["macro_f1"]
                            processed = cell["alpha_metrics"][f"{alpha:g}"][endpoint][decoder]["macro_f1"]
                            degradation.append(clean - noisy)
                            recovery.append(processed - noisy)
                            per_denoiser[cell["denoiser"]].append(processed - noisy)
                    den_values = {den: average(values)
                                  for den, values in per_denoiser.items()}
                    for den, value in den_values.items():
                        denoiser_pool[den].append(value)
                    subject_rows[str(subject)] = {
                        "clean": average(clean_values),
                        "degradation": average(degradation),
                        "recovery": average(recovery),
                        "denoiser_recovery": den_values,
                    }
                denoiser_recovery = {
                    den: average(values) for den, values in denoiser_pool.items()
                }
                mean_clean = average(row["clean"] for row in subject_rows.values())
                mean_degradation = average(row["degradation"] for row in subject_rows.values())
                mean_recovery = average(row["recovery"] for row in subject_rows.values())
                positive_subjects = sum(row["recovery"] > 0 for row in subject_rows.values())
                positive_denoisers = sum(value > 0 for value in denoiser_recovery.values())
                passed = bool(
                    mean_clean >= 0.55 and mean_degradation >= 0.03 and
                    mean_recovery >= 0.015 and positive_subjects >= 3 and
                    positive_denoisers >= 2)
                families[key] = {
                    "endpoint": endpoint,
                    "decoder": decoder,
                    "mean_clean": mean_clean,
                    "mean_degradation": mean_degradation,
                    "mean_recovery": mean_recovery,
                    "positive_subjects": positive_subjects,
                    "n_subjects": len(subjects),
                    "positive_denoisers": positive_denoisers,
                    "denoiser_recovery": denoiser_recovery,
                    "subject_rows": subject_rows,
                    "development_gate_pass": passed,
                }
        passed = [row for row in families.values() if row["development_gate_pass"]]
        task_pass = bool(
            len(passed) >= 3 and
            {row["endpoint"] for row in passed} == set(ENDPOINTS) and
            {row["decoder"] for row in passed} == set(DECODERS))
        protocol_rows[protocol] = {
            "alpha_by_noise": alpha_by_noise,
            "alpha_screen": alpha_screen,
            "families": families,
            "passed_families": len(passed),
            "task_level_development_gate_pass": task_pass,
            "mean_recovery_across_families": average(
                row["mean_recovery"] for row in families.values()),
        }

    eligible = [name for name, row in protocol_rows.items()
                if row["task_level_development_gate_pass"]]
    selected = None
    if eligible:
        selected = max(
            eligible,
            key=lambda name: (protocol_rows[name]["passed_families"],
                              protocol_rows[name]["mean_recovery_across_families"]),
        )
    payload = {
        "protocol_id": "emotion_deap_v2_denoiser_aware_20260926",
        "amendment_id": "v2_dev_residual_strength_screen",
        "development_only": True,
        "subjects": list(subjects),
        "protocols": protocol_rows,
        "selected_protocol_for_method_gate": selected,
        "method_gate_enabled": selected is not None,
    }
    out = experiment_root / "analysis_dev_alpha"
    out.mkdir(parents=True, exist_ok=True)
    base.atomic_json(out / "summary.json", payload)
    lines = [
        "# DEAP v2 residual-strength development screen", "",
        "One artifact-specific alpha is shared across endpoints, decoders, SNRs and denoisers within each protocol.", "",
        "| Protocol | Endpoint | Decoder | Clean | Degradation | Recovery | Positive subjects | Positive denoisers | Pass |",
        "|---|---|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for protocol in ("noise_augmented", "denoiser_aware"):
        alphas = protocol_rows[protocol]["alpha_by_noise"]
        lines.extend(["", f"{protocol} alphas: " + ", ".join(
            f"{noise}={alphas[noise]:g}" for noise in NOISES), ""])
        for key in ("V|TSception", "V|DeepConvNet", "A|TSception", "A|DeepConvNet"):
            row = protocol_rows[protocol]["families"][key]
            lines.append(
                f"| {protocol} | {row['endpoint']} | {row['decoder']} | "
                f"{row['mean_clean']:.4f} | {row['mean_degradation']:.4f} | "
                f"{row['mean_recovery']:.4f} | "
                f"{row['positive_subjects']}/{row['n_subjects']} | "
                f"{row['positive_denoisers']}/3 | "
                f"{'PASS' if row['development_gate_pass'] else 'FAIL'} |")
    lines.extend(["", f"Selected for method gate: {selected or 'none'}", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return payload


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("train-eval", "analyze", "alpha-eval", "analyze-alpha"), required=True)
    parser.add_argument("--source-root", type=Path,
                        default=Path("/data2/ylhan2025/10_TSception-main/train_decode"))
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--base-code", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(DEV_SUBJECTS))
    parser.add_argument("--protocol", choices=("noise_augmented", "denoiser_aware"))
    parser.add_argument("--denoiser", choices=DENOISERS)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    base = load_base(args.base_code)
    base.seed_all(MASTER_SEED)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.stage in {"train-eval", "alpha-eval"}:
        if args.protocol is None:
            raise SystemExit("--protocol is required for train-eval")
        if args.protocol == "denoiser_aware" and args.denoiser is None:
            raise SystemExit("--denoiser is required for denoiser_aware")
        denoiser = args.denoiser if args.protocol == "denoiser_aware" else None
        for subject in args.subjects:
            if args.stage == "train-eval":
                train_subject(base, args.source_root, args.experiment_root, subject,
                              args.protocol, denoiser, device)
                evaluate_subject(base, args.source_root, args.experiment_root, subject,
                                 args.protocol, denoiser, device)
            else:
                evaluate_alpha_subject(
                    base, args.source_root, args.experiment_root, subject,
                    args.protocol, denoiser, device)
    elif args.stage == "analyze":
        analyze_development(base, args.experiment_root, args.subjects)
    else:
        analyze_alpha_development(base, args.experiment_root, args.subjects)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
