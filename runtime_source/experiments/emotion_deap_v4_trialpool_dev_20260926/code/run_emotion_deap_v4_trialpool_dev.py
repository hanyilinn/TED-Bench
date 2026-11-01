#!/usr/bin/env python3
"""Development-only DEAP A/DeepConvNet trial-pooling loss experiment.

The original protocol trains on 4-second segment labels but reports trial-level
macro-F1 after averaging 15 segment logits. This candidate aligns the primary
training loss with the reported trial-level decision. It is exploratory: every
DEAP subject has already appeared in earlier aggregate analyses.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


MASTER_SEED = 20260926
DEV_SUBJECTS = (0, 14, 16, 30, 1, 5, 9, 13, 17, 21, 25, 29)
ARM = "A_DC_trialpool_seg025"
HP = {
    "learning_rate": 5e-4,
    "weight_decay": 1e-4,
    "trial_batch_size": 4,
    "dropout": 0.25,
    "trial_loss_weight": 1.0,
    "segment_loss_weight": 0.25,
    "max_epochs": 120,
    "min_early_stop_epoch": 20,
    "patience": 15,
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoint_path(root: Path, subject: int, fold: int) -> Path:
    return root / "models" / ARM / f"sub{subject:02d}" / f"fold{fold}.pt"


def train_fold(base, mix, source_root: Path, experiment_root: Path,
               subject: int, fold: int, train_idx: np.ndarray,
               val_idx: np.ndarray, test_idx: np.ndarray,
               clean: np.ndarray, variant: np.ndarray,
               labels: np.ndarray, device: torch.device):
    # Match the v2 baseline initialization seed for a controlled loss comparison.
    seed = base.stable_seed(
        MASTER_SEED, "v2", "noise_augmented", "shared", "A",
        "DeepConvNet", subject, fold)
    base.seed_all(seed)
    model = mix.make_deepconv(base, source_root, device)
    train_x = base.window_global_z(variant[train_idx])[:, :, None]
    train_y = labels[train_idx]
    counts = np.bincount(train_y, minlength=2).astype(np.float32)
    class_weights = len(train_y) / (2.0 * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=HP["learning_rate"],
        weight_decay=HP["weight_decay"])
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=HP["trial_batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(seed), pin_memory=True,
        num_workers=0,
    )

    best_score, best_epoch, best_state, stale = -1.0, 0, None, 0
    history = []
    for epoch in range(1, HP["max_epochs"] + 1):
        model.train()
        losses = []
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            batch = len(y)
            logits = model(x.reshape(batch * 15, 1, 28, 512))
            segment_logits = logits.reshape(batch, 15, 2)
            trial_logits = segment_logits.mean(dim=1)
            loss = (HP["trial_loss_weight"] * criterion(trial_logits, y) +
                    HP["segment_loss_weight"] * criterion(
                        logits, y.repeat_interleave(15)))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        clean_val = base.evaluate_model(model, clean[val_idx], labels[val_idx], device)
        variant_val = base.evaluate_model(
            model, variant[val_idx], labels[val_idx], device)
        score = 0.5 * (clean_val["macro_f1"] + variant_val["macro_f1"])
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "clean_val_macro_f1": clean_val["macro_f1"],
            "variant_val_macro_f1": variant_val["macro_f1"],
            "selection_score": score,
        })
        if score > best_score + 1e-8:
            best_score, best_epoch = score, epoch
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch >= HP["min_early_stop_epoch"] and stale >= HP["patience"]:
            break
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    payload = {
        "arm": ARM, "development_only": True,
        "subject": subject, "fold": fold, "seed": seed,
        "train_idx": train_idx.tolist(), "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(), "hyperparameters": HP,
        "best_epoch": best_epoch, "best_selection_score": best_score,
        "history": history, "state_dict": best_state,
    }
    path = checkpoint_path(experiment_root, subject, fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return payload


def evaluate_subject(base, mix, source_root: Path, experiment_root: Path,
                     subject: int, clean: np.ndarray, variant: np.ndarray,
                     labels: np.ndarray, device: torch.device):
    bundle = []
    for fold in range(5):
        saved = torch.load(
            checkpoint_path(experiment_root, subject, fold),
            map_location="cpu", weights_only=False)
        model = mix.make_deepconv(base, source_root, device)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        bundle.append((np.asarray(saved["test_idx"], dtype=np.int64), model))
    clean_metrics = base.evaluate_bundle(bundle, clean, labels, device)
    variant_metrics = base.evaluate_bundle(bundle, variant, labels, device)
    result = {
        "arm": ARM, "subject": subject, "development_only": True,
        "clean": clean_metrics, "train_partition_variant": variant_metrics,
        "variant_degradation": clean_metrics["macro_f1"] -
                               variant_metrics["macro_f1"],
        "interpretation": "Variant uses training artifact partition and is a screening diagnostic, not the frozen test corruption grid.",
    }
    path = experiment_root / "subject_summaries" / f"sub{subject:02d}.json"
    base.atomic_json(path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--base-code", type=Path, required=True)
    parser.add_argument("--mix-code", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(DEV_SUBJECTS))
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if any(subject not in DEV_SUBJECTS for subject in args.subjects):
        raise SystemExit("this exploratory run is restricted to the 12 development subjects")
    if any(fold not in range(5) for fold in args.folds):
        raise SystemExit("folds must be 0..4")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    base = load_module("deap_v1_base_v4", args.base_code)
    mix = load_module("deap_v2_mix_v4", args.mix_code)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for subject in args.subjects:
        clean, variant, assignment = mix.make_variant_data(
            base, args.source_root, args.experiment_root, subject, 0.5)
        _, labels = base.load_subject(args.source_root, "A", subject)
        skf = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=MASTER_SEED + subject)
        for fold, (trainval_idx, test_idx) in enumerate(
                skf.split(np.zeros(40), labels)):
            if fold not in args.folds:
                continue
            train_idx, val_idx = train_test_split(
                trainval_idx, test_size=0.2,
                stratify=labels[trainval_idx],
                random_state=base.stable_seed(
                    MASTER_SEED, "A", subject, fold, "val"))
            path = checkpoint_path(args.experiment_root, subject, fold)
            if path.exists():
                print(f"[train] skip sub{subject:02d}/fold{fold}", flush=True)
                continue
            payload = train_fold(
                base, mix, args.source_root, args.experiment_root,
                subject, fold, train_idx, val_idx, test_idx,
                clean, variant, labels, device)
            print(f"[train] sub{subject:02d}/fold{fold} "
                  f"epoch={payload['best_epoch']} "
                  f"val={payload['best_selection_score']:.4f}", flush=True)
        if all(checkpoint_path(args.experiment_root, subject, fold).exists()
               for fold in range(5)):
            result = evaluate_subject(
                base, mix, args.source_root, args.experiment_root,
                subject, clean, variant, labels, device)
            print(f"[eval] sub{subject:02d} "
                  f"clean={result['clean']['macro_f1']:.4f} "
                  f"variant={result['train_partition_variant']['macro_f1']:.4f}",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
