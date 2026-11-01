#!/usr/bin/env python3
"""FACED development-only full-outer-train fixed-epoch decoder trial."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from run_emotion_faced_v1_decoder_pilot import (
    FAMILIES, make_model, norm, predict, seed_all, seed_from,
)


MASTER_SEED = 20260926
FIXED_EPOCHS = {"V_TS": 8, "A_TS": 7, "V_DC": 6, "A_DC": 6}


def run(args):
    allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
    allowed = set(allocation["development_subjects"])
    if len(allowed) != 20 or args.subject not in allowed:
        raise RuntimeError("subject outside FACED preallocated development set")
    endpoint, decoder, augmented_mode = FAMILIES[args.family]
    with np.load(args.cache_root / f"{args.subject}.npz", allow_pickle=False) as cache:
        clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(cache[f"labels_{endpoint}"], dtype=np.int64)
    if clean.shape != (28, 8, 30, 512) or labels.shape != (28,):
        raise RuntimeError("unexpected FACED development cache geometry")
    counts = np.bincount(labels, minlength=2)
    out_dir = args.output_root / args.arm / args.family / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if counts.min() < 4:
        payload = {"status": "ineligible", "subject": args.subject,
                   "family": args.family, "arm": args.arm,
                   "reason": "fewer than four video trials in one class",
                   "class_counts": counts.tolist()}
        summary_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"[fixed] INELIGIBLE {args.subject} {args.family} {args.arm}", flush=True)
        return
    if summary_path.exists():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        if saved.get("status") == "complete":
            print(f"[fixed] skip existing {args.subject} {args.family} {args.arm}", flush=True)
            return
    variant = None
    assigned = None
    if args.arm == "augmented":
        with np.load(args.variant_root / f"{args.subject}.npz", allow_pickle=False) as data:
            variant = np.asarray(data["variant_segments_uv"], dtype=np.float32)
        manifest = json.loads((args.variant_root / f"{args.subject}.json").read_text(encoding="utf-8"))
        assigned = {int(k) for k in manifest["assignment"]}
        if variant.shape != clean.shape or len(assigned) != 14:
            raise RuntimeError("invalid training-augmentation variant")
    subject_num = int(args.subject.split("-")[1])
    skf = StratifiedKFold(n_splits=4, shuffle=True,
                          random_state=MASTER_SEED + subject_num)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    pred = np.full(28, -1, dtype=np.int64)
    folds = []
    hp = {"lr": 1e-3 if decoder == "TSception" else 5e-4,
          "weight_decay": 1e-4, "batch_size": 64,
          "fixed_epochs": FIXED_EPOCHS[args.family]}
    for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros(28), labels)):
        if args.arm == "clean":
            train_trials = clean[train_idx]
            train_labels = labels[train_idx]
        elif augmented_mode == "replace50":
            train_trials = variant[train_idx]
            train_labels = labels[train_idx]
        else:
            augmented_idx = np.asarray([i for i in train_idx if int(i) in assigned], dtype=np.int64)
            train_trials = np.concatenate([clean[train_idx], variant[augmented_idx]])
            train_labels = np.concatenate([labels[train_idx], labels[augmented_idx]])
        train_x = norm(train_trials).reshape(-1, 1, 30, 512)
        train_y = np.repeat(train_labels, 8)
        seed = seed_from(MASTER_SEED, "FACED", args.family, args.subject, fold)
        seed_all(seed)
        model = make_model(args.source_root, decoder).to(device)
        train_counts = np.bincount(train_labels, minlength=2).astype(np.float32)
        weights = len(train_labels) / (2 * np.maximum(train_counts, 1))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                      weight_decay=hp["weight_decay"])
        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
            batch_size=hp["batch_size"], shuffle=True,
            generator=torch.Generator().manual_seed(seed), pin_memory=True, num_workers=0)
        for epoch in range(1, hp["fixed_epochs"] + 1):
            model.train()
            for x, y in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
        fold_logits = predict(model, clean[test_idx], device)
        fold_pred = fold_logits.mean(axis=1).argmax(axis=1)
        if np.any(pred[test_idx] != -1):
            raise RuntimeError("overlapping outer-test trials")
        pred[test_idx] = fold_pred
        fold_payload = {"amendment_id": "emotion_faced_v1_full_outer_train_fixed_epoch_dev_20260926",
                        "arm": args.arm, "family": args.family, "subject": args.subject,
                        "fold": fold, "seed": seed, "train_idx": train_idx.tolist(),
                        "test_idx": test_idx.tolist(), "hyperparameters": hp,
                        "n_training_trials": int(len(train_labels)),
                        "test_predictions": fold_pred.tolist(),
                        "state_dict": {k: v.detach().cpu().clone()
                                       for k, v in model.state_dict().items()}}
        target = out_dir / f"fold{fold}.pt"
        temp = target.with_suffix(".tmp")
        torch.save(fold_payload, temp)
        temp.replace(target)
        folds.append({k: v for k, v in fold_payload.items() if k != "state_dict"})
        print(f"[fixed] {args.arm}/{args.family}/{args.subject}/fold{fold} "
              f"test_acc={float(accuracy_score(labels[test_idx], fold_pred)):.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(pred == -1):
        raise RuntimeError("incomplete outer-test coverage")
    majority = np.full_like(labels, counts.argmax())
    result = {"status": "complete", "stage": "FACED development fixed-epoch screen",
              "subject": args.subject, "endpoint": endpoint, "decoder": decoder,
              "family": args.family, "arm": args.arm, "class_counts": counts.tolist(),
              "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
              "accuracy": float(accuracy_score(labels, pred)),
              "majority_macro_f1": float(f1_score(labels, majority, average="macro", zero_division=0)),
              "labels": labels.tolist(), "predictions": pred.tolist(), "folds": folds}
    summary_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[fixed] COMPLETE {args.arm}/{args.family}/{args.subject} "
          f"macro_f1={result['macro_f1']:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--variant-root", type=Path, required=True)
    p.add_argument("--development-allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--family", choices=tuple(FAMILIES), required=True)
    p.add_argument("--arm", choices=("clean", "augmented"), required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
