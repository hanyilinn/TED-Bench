#!/usr/bin/env python3
"""FACED development-only decoder geometry and one-fold outcome pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


MASTER_SEED = 20260926
PILOT = ("sub-000", "sub-001", "sub-041", "sub-100")
FAMILIES = {
    "V_TS": ("V", "TSception", "replace50"),
    "A_TS": ("A", "TSception", "replace50"),
    "V_DC": ("V", "DeepConvNet", "concat50"),
    "A_DC": ("A", "DeepConvNet", "replace50"),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_from(*parts: object) -> int:
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return ((x - x.mean(axis=(-2, -1), keepdims=True)) /
            np.maximum(x.std(axis=(-2, -1), keepdims=True), 1e-6)).astype(np.float32)


def metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
    pred = logits.mean(axis=1).argmax(axis=1)
    return {
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, pred)),
        "n_trials": int(len(labels)),
    }


@torch.no_grad()
def predict(model: nn.Module, trials: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    flat = norm(trials).reshape(-1, 1, 30, 512)
    out = []
    for start in range(0, len(flat), 128):
        batch = torch.from_numpy(flat[start:start + 128]).to(device)
        out.append(model(batch).detach().cpu().numpy())
    return np.concatenate(out).reshape(len(trials), 8, 2)


def make_model(source_root: Path, decoder: str) -> nn.Module:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source_root))
    if decoder == "TSception":
        from networks import TSception
        return TSception(num_classes=2, input_size=(1, 30, 512),
                         sampling_rate=128, num_T=15, num_S=15, hidden=32,
                         dropout_rate=0.5)
    from baselines import deepConvNet
    return deepConvNet(nChan=30, nTime=512, nClass=2, dropoutP=0.25)


def train_one(args, sid: str, family: str) -> None:
    endpoint, decoder, mode = FAMILIES[family]
    cache_path = args.cache_root / f"{sid}.npz"
    variant_path = args.variant_root / f"{sid}.npz"
    with np.load(cache_path, allow_pickle=False) as cache:
        clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(cache[f"labels_{endpoint}"], dtype=np.int64)
        channels = tuple(str(c) for c in cache["channels"])
    with np.load(variant_path, allow_pickle=False) as variant_cache:
        variant = np.asarray(variant_cache["variant_segments_uv"], dtype=np.float32)
    variant_manifest = json.loads(
        (args.variant_root / f"{sid}.json").read_text(encoding="utf-8"))
    if variant_manifest["source_cache_sha256"] != digest(cache_path):
        raise RuntimeError("variant/cache mismatch")
    if clean.shape != (28, 8, 30, 512) or variant.shape != clean.shape:
        raise RuntimeError(f"invalid model input geometry: {clean.shape} {variant.shape}")
    if len(channels) != 30 or len(set(channels)) != 30:
        raise RuntimeError("invalid scalp-channel count")
    class_counts = np.bincount(labels, minlength=2)
    fold = args.fold
    output = args.output_root / family / sid / f"fold{fold}.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    if class_counts.min() < 4:
        reason = {"status": "ineligible", "subject": sid, "family": family,
                  "class_counts": class_counts.tolist(), "reason": "<4 trials in a class"}
        (output.parent / f"fold{fold}.json").write_text(json.dumps(reason, indent=2) + "\n")
        print(f"[pilot] INELIGIBLE {sid} {family} {class_counts.tolist()}", flush=True)
        return
    if output.exists():
        print(f"[pilot] skip existing {sid} {family}", flush=True)
        return
    subject_num = int(sid.split("-")[1])
    skf = StratifiedKFold(n_splits=4, shuffle=True,
                          random_state=MASTER_SEED + subject_num)
    trainval_idx, test_idx = list(skf.split(np.zeros(28), labels))[fold]
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=0.2, stratify=labels[trainval_idx],
        random_state=seed_from(MASTER_SEED, "FACED", endpoint, sid, fold, "val"))
    if set(train_idx) & set(val_idx) or set(train_idx) & set(test_idx) or set(val_idx) & set(test_idx):
        raise RuntimeError("trial split leakage")
    seed = seed_from(MASTER_SEED, "FACED", family, sid, fold)
    seed_all(seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = make_model(args.source_root, decoder).to(device)
    if mode == "replace50":
        train_trials = variant[train_idx]
        train_labels = labels[train_idx]
    else:
        assignment = {int(k) for k in variant_manifest["assignment"]}
        augmented_idx = np.asarray([i for i in train_idx if int(i) in assignment], dtype=np.int64)
        train_trials = np.concatenate([clean[train_idx], variant[augmented_idx]])
        train_labels = np.concatenate([labels[train_idx], labels[augmented_idx]])
    train_x = norm(train_trials).reshape(-1, 1, 30, 512)
    train_y = np.repeat(train_labels, 8)
    hp = {"lr": 1e-3 if decoder == "TSception" else 5e-4,
          "weight_decay": 1e-4, "batch_size": 64,
          "max_epochs": 120, "min_epochs": 20, "patience": 15}
    counts = np.bincount(train_labels, minlength=2).astype(np.float32)
    weights = len(train_labels) / (2 * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                  weight_decay=hp["weight_decay"])
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=hp["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(seed), pin_memory=True, num_workers=0)
    best_score, best_epoch, best_state, stale = -1.0, 0, None, 0
    history = []
    for epoch in range(1, hp["max_epochs"] + 1):
        model.train()
        losses = []
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        clean_val = metrics(predict(model, clean[val_idx], device), labels[val_idx])
        variant_val = metrics(predict(model, variant[val_idx], device), labels[val_idx])
        score = 0.5 * (clean_val["macro_f1"] + variant_val["macro_f1"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "clean_val_macro_f1": clean_val["macro_f1"],
                        "variant_val_macro_f1": variant_val["macro_f1"],
                        "selection_score": score})
        if score > best_score + 1e-8:
            best_score, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch >= hp["min_epochs"] and stale >= hp["patience"]:
            break
    if best_state is None:
        raise RuntimeError("no checkpoint selected")
    model.load_state_dict(best_state)
    clean_test = metrics(predict(model, clean[test_idx], device), labels[test_idx])
    payload = {
        "stage": "development_pilot", "subject": sid, "family": family, "fold": fold,
        "endpoint": endpoint, "decoder": decoder, "mode": mode,
        "seed": seed, "train_idx": train_idx.tolist(), "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(), "class_counts": class_counts.tolist(),
        "cache_sha256": digest(cache_path), "variant_sha256": digest(variant_path),
        "hyperparameters": hp, "n_train_trials": len(train_labels),
        "best_epoch": best_epoch, "best_selection_score": best_score,
        "clean_test": clean_test, "history": history, "state_dict": best_state,
    }
    temp = output.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(output)
    manifest = {k: v for k, v in payload.items() if k not in {"history", "state_dict"}}
    manifest["status"] = "complete"
    (output.parent / f"fold{fold}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[pilot] COMPLETE {sid} {family} epoch={best_epoch} "
          f"val={best_score:.4f} clean_test={clean_test['macro_f1']:.4f}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--variant-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--family", choices=tuple(FAMILIES), required=True)
    p.add_argument("--fold", type=int, choices=range(4), default=0)
    p.add_argument("--development-allocation", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    allowed = set(PILOT)
    if args.development_allocation is not None:
        allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
        allowed = set(allocation["development_subjects"])
        if len(allowed) != 20 or not set(PILOT) <= allowed:
            raise RuntimeError("unexpected FACED development allocation")
    if args.subject not in allowed:
        raise ValueError(f"subject {args.subject} outside permitted development set")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    train_one(args, args.subject, args.family)


if __name__ == "__main__":
    main()
