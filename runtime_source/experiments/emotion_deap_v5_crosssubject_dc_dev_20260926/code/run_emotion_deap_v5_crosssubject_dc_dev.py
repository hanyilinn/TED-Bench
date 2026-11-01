#!/usr/bin/env python3
"""Subject-disjoint DeepConvNet A pretraining and per-subject fine-tuning.

All subjects here belong to the previously seen DEAP development set. A subject
is excluded from both pretraining and pretraining validation before that
subject's own trial-level 5-fold training/evaluation begins.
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


SEED = 20260926
FOLDS = {
    0: {
        "train": (9, 13, 17, 21, 25, 29),
        "validation": (1, 5),
        "evaluation": (0, 14, 16, 30),
    },
    1: {
        "train": (16, 30, 17, 21, 25, 29),
        "validation": (0, 14),
        "evaluation": (1, 5, 9, 13),
    },
    2: {
        "train": (16, 30, 1, 5, 9, 13),
        "validation": (0, 14),
        "evaluation": (17, 21, 25, 29),
    },
}
PRETRAIN = {
    "lr": 3e-4, "weight_decay": 1e-4, "batch_size": 64,
    "max_epochs": 40, "min_early_stop_epoch": 10, "patience": 8,
}
FINETUNE = {
    "lr": 1e-4, "weight_decay": 1e-4, "batch_size": 64,
    "max_epochs": 80, "min_early_stop_epoch": 15, "patience": 12,
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pretrain_path(root: Path, fold_id: int) -> Path:
    return root / "models" / f"pretrain_fold{fold_id}.pt"


def finetune_path(root: Path, subject: int, trial_fold: int) -> Path:
    return root / "models" / "finetune" / f"sub{subject:02d}" / f"fold{trial_fold}.pt"


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, seed: int):
    return DataLoader(
        TensorDataset(torch.from_numpy(x[:, None]), torch.from_numpy(y)),
        batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=True, num_workers=0,
    )


def weighted_loss(y: np.ndarray, device: torch.device):
    counts = np.bincount(y, minlength=2).astype(np.float32)
    weights = len(y) / (2.0 * np.maximum(counts, 1.0))
    return nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device))


def pretrain(base, mix, source_root: Path, root: Path,
             fold_id: int, device: torch.device):
    path = pretrain_path(root, fold_id)
    if path.exists():
        print(f"[pretrain] skip fold{fold_id}", flush=True)
        return torch.load(path, map_location="cpu", weights_only=False)
    split = FOLDS[fold_id]
    if set(split["train"]) & set(split["validation"]):
        raise RuntimeError("pretraining train/validation overlap")
    if set(split["evaluation"]) & (
            set(split["train"]) | set(split["validation"])):
        raise RuntimeError("evaluation subject leaked into pretraining")
    seed = base.stable_seed(SEED, "v5", "crosssubject_pretrain", fold_id)
    base.seed_all(seed)
    train_x, train_y = [], []
    for subject in split["train"]:
        raw, labels = base.load_subject(source_root, "A", subject)
        clean = base.clean_filter(raw)
        train_x.append(base.window_global_z(clean).reshape(-1, 28, 512))
        train_y.append(np.repeat(labels, 15))
    x = np.concatenate(train_x).astype(np.float32, copy=False)
    y = np.concatenate(train_y).astype(np.int64, copy=False)
    loader = make_loader(x, y, PRETRAIN["batch_size"], seed)
    validation = []
    for subject in split["validation"]:
        raw, labels = base.load_subject(source_root, "A", subject)
        validation.append((subject, base.clean_filter(raw), labels))
    model = mix.make_deepconv(base, source_root, device)
    criterion = weighted_loss(y, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=PRETRAIN["lr"],
        weight_decay=PRETRAIN["weight_decay"])
    best_score, best_epoch, best_state, stale = -1.0, 0, None, 0
    history = []
    for epoch in range(1, PRETRAIN["max_epochs"] + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        subject_f1 = {
            str(subject): base.evaluate_model(model, clean, labels, device)["macro_f1"]
            for subject, clean, labels in validation
        }
        score = float(np.mean(list(subject_f1.values())))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "validation_subject_macro_f1": subject_f1,
                        "selection_score": score})
        if score > best_score + 1e-8:
            best_score, best_epoch = score, epoch
            best_state = {name: tensor.detach().cpu().clone()
                          for name, tensor in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch >= PRETRAIN["min_early_stop_epoch"] and stale >= PRETRAIN["patience"]:
            break
    if best_state is None:
        raise RuntimeError("pretraining produced no checkpoint")
    payload = {
        "stage": "pretrain", "development_only": True,
        "fold_id": fold_id, "subject_split": split, "seed": seed,
        "hyperparameters": PRETRAIN, "best_epoch": best_epoch,
        "best_validation_score": best_score, "history": history,
        "state_dict": best_state,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    print(f"[pretrain] fold{fold_id} epoch={best_epoch} "
          f"val={best_score:.4f}", flush=True)
    return payload


def finetune_subject(base, mix, source_root: Path, root: Path,
                     fold_id: int, subject: int, pretrained: dict,
                     device: torch.device):
    if subject not in FOLDS[fold_id]["evaluation"]:
        raise RuntimeError("subject is not in this fold's evaluation set")
    clean, variant, _ = mix.make_variant_data(
        base, source_root, root, subject, 0.5)
    _, labels = base.load_subject(source_root, "A", subject)
    skf = StratifiedKFold(n_splits=5, shuffle=True,
                          random_state=SEED + subject)
    for trial_fold, (trainval_idx, test_idx) in enumerate(
            skf.split(np.zeros(40), labels)):
        path = finetune_path(root, subject, trial_fold)
        if path.exists():
            print(f"[finetune] skip sub{subject:02d}/fold{trial_fold}", flush=True)
            continue
        train_idx, val_idx = train_test_split(
            trainval_idx, test_size=0.2, stratify=labels[trainval_idx],
            random_state=base.stable_seed(
                SEED, "A", subject, trial_fold, "val"))
        seed = base.stable_seed(SEED, "v5", "finetune", subject, trial_fold)
        base.seed_all(seed)
        model = mix.make_deepconv(base, source_root, device)
        model.load_state_dict(pretrained["state_dict"])
        x = base.window_global_z(variant[train_idx]).reshape(-1, 28, 512)
        y = np.repeat(labels[train_idx], 15).astype(np.int64)
        loader = make_loader(x, y, FINETUNE["batch_size"], seed)
        criterion = weighted_loss(y, device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=FINETUNE["lr"],
            weight_decay=FINETUNE["weight_decay"])
        best_score, best_epoch, best_state, stale = -1.0, 0, None, 0
        history = []
        for epoch in range(1, FINETUNE["max_epochs"] + 1):
            model.train()
            losses = []
            for xb, yb in loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            clean_val = base.evaluate_model(model, clean[val_idx], labels[val_idx], device)
            variant_val = base.evaluate_model(
                model, variant[val_idx], labels[val_idx], device)
            score = 0.5 * (clean_val["macro_f1"] + variant_val["macro_f1"])
            history.append({
                "epoch": epoch, "train_loss": float(np.mean(losses)),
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
            if epoch >= FINETUNE["min_early_stop_epoch"] and stale >= FINETUNE["patience"]:
                break
        if best_state is None:
            raise RuntimeError("fine-tuning produced no checkpoint")
        payload = {
            "stage": "finetune", "development_only": True,
            "pretrain_fold_id": fold_id, "subject": subject,
            "trial_fold": trial_fold, "seed": seed,
            "train_idx": train_idx.tolist(), "val_idx": val_idx.tolist(),
            "test_idx": test_idx.tolist(), "hyperparameters": FINETUNE,
            "best_epoch": best_epoch, "best_validation_score": best_score,
            "history": history, "state_dict": best_state,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        print(f"[finetune] sub{subject:02d}/fold{trial_fold} "
              f"epoch={best_epoch} val={best_score:.4f}", flush=True)

    bundle = []
    for trial_fold in range(5):
        saved = torch.load(finetune_path(root, subject, trial_fold),
                           map_location="cpu", weights_only=False)
        model = mix.make_deepconv(base, source_root, device)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        bundle.append((np.asarray(saved["test_idx"], dtype=np.int64), model))
    clean_metrics = base.evaluate_bundle(bundle, clean, labels, device)
    variant_metrics = base.evaluate_bundle(bundle, variant, labels, device)
    result = {
        "experiment_id": "emotion_deap_v5_crosssubject_dc_dev_20260926",
        "development_only": True, "subject": subject,
        "pretrain_fold_id": fold_id,
        "pretrain_subjects": FOLDS[fold_id]["train"],
        "pretrain_validation_subjects": FOLDS[fold_id]["validation"],
        "clean": clean_metrics, "train_partition_variant": variant_metrics,
        "variant_degradation": clean_metrics["macro_f1"] -
                               variant_metrics["macro_f1"],
    }
    base.atomic_json(root / "subject_summaries" / f"sub{subject:02d}.json", result)
    print(f"[eval] sub{subject:02d} clean={clean_metrics['macro_f1']:.4f} "
          f"variant={variant_metrics['macro_f1']:.4f}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--base-code", type=Path, required=True)
    parser.add_argument("--mix-code", type=Path, required=True)
    parser.add_argument("--fold-id", type=int, choices=tuple(FOLDS), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    base = load_module("deap_v1_base_v5", args.base_code)
    mix = load_module("deap_v2_mix_v5", args.mix_code)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    pretrained = pretrain(
        base, mix, args.source_root, args.experiment_root,
        args.fold_id, device)
    for subject in FOLDS[args.fold_id]["evaluation"]:
        finetune_subject(
            base, mix, args.source_root, args.experiment_root,
            args.fold_id, subject, pretrained, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
