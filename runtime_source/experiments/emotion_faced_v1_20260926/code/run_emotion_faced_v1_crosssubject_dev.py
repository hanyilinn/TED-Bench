#!/usr/bin/env python3
"""FACED development-only subject-disjoint waveform decoder comparison."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from run_emotion_faced_v1_decoder_pilot import (
    FAMILIES, make_model, metrics, norm, predict, seed_all, seed_from,
)


def load_subject(cache_root: Path, variant_root: Path, sid: str,
                 endpoint: str, augmented: bool):
    with np.load(cache_root / f"{sid}.npz", allow_pickle=False) as data:
        clean = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(data[f"labels_{endpoint}"], dtype=np.int64)
    if clean.shape != (28, 8, 30, 512) or labels.shape != (28,):
        raise RuntimeError(f"invalid FACED cache geometry: {sid}")
    variant = None
    assigned = None
    if augmented:
        with np.load(variant_root / f"{sid}.npz", allow_pickle=False) as data:
            variant = np.asarray(data["variant_segments_uv"], dtype=np.float32)
        manifest = json.loads((variant_root / f"{sid}.json").read_text(encoding="utf-8"))
        assigned = np.asarray(sorted(int(k) for k in manifest["assignment"]), dtype=np.int64)
        if variant.shape != clean.shape or len(assigned) != 14:
            raise RuntimeError(f"invalid training variant: {sid}")
    return clean, variant, labels, assigned


def score_validation(model, val_data: dict, augmented: bool, device: torch.device):
    scores = []
    for clean, variant, labels, _ in val_data.values():
        clean_score = metrics(predict(model, clean, device), labels)["macro_f1"]
        if augmented:
            variant_score = metrics(predict(model, variant, device), labels)["macro_f1"]
            scores.append(0.5 * (clean_score + variant_score))
        else:
            scores.append(clean_score)
    return float(np.mean(scores))


def run(args):
    endpoint, decoder, mode = FAMILIES[args.family]
    allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
    development = allocation["development_subjects"]
    if len(development) != 20 or len(set(development)) != 20:
        raise RuntimeError("unexpected FACED development allocation")
    eligible, exclusions = [], {}
    for sid in sorted(development):
        with np.load(args.cache_root / f"{sid}.npz", allow_pickle=False) as cache:
            labels = np.asarray(cache[f"labels_{endpoint}"], dtype=np.int64)
        counts = np.bincount(labels, minlength=2)
        if counts.min() < 4:
            exclusions[sid] = counts.tolist()
        else:
            eligible.append(sid)
    if len(eligible) < 8:
        raise RuntimeError("insufficient eligible development subjects")
    splitter = GroupKFold(n_splits=4)
    splits = list(splitter.split(np.zeros(len(eligible)), groups=eligible))
    trainval_idx, test_idx = splits[args.fold]
    trainval = [eligible[i] for i in trainval_idx]
    test_ids = [eligible[i] for i in test_idx]
    rng = np.random.default_rng(seed_from(20260926, "FACED", "crosssubject",
                                           args.arm, args.family, args.fold, "val"))
    shuffled = list(rng.permutation(trainval))
    n_val = max(2, round(0.2 * len(shuffled)))
    val_ids = sorted(shuffled[:n_val])
    train_ids = sorted(shuffled[n_val:])
    if set(train_ids) & set(val_ids) or set(train_ids) & set(test_ids) or set(val_ids) & set(test_ids):
        raise RuntimeError("subject-disjoint split violated")
    augmented = args.arm == "augmented"
    train_data = {sid: load_subject(args.cache_root, args.variant_root, sid, endpoint, augmented)
                  for sid in train_ids}
    val_data = {sid: load_subject(args.cache_root, args.variant_root, sid, endpoint, augmented)
                for sid in val_ids}
    test_data = {sid: load_subject(args.cache_root, args.variant_root, sid, endpoint, False)
                 for sid in test_ids}
    output = args.output_root / args.arm / args.family / f"fold{args.fold}.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        print(f"[cross] skip existing {args.arm}/{args.family}/fold{args.fold}", flush=True)
        return
    trials, labels_train = [], []
    for clean, variant, labels, assigned in train_data.values():
        if not augmented:
            trials.append(clean)
            labels_train.append(labels)
        elif mode == "replace50":
            trials.append(variant)
            labels_train.append(labels)
        else:
            trials.extend([clean, variant[assigned]])
            labels_train.extend([labels, labels[assigned]])
    train_trials = np.concatenate(trials, axis=0)
    train_labels = np.concatenate(labels_train)
    train_x = norm(train_trials).reshape(-1, 1, 30, 512)
    train_y = np.repeat(train_labels, 8)
    hp = {"lr": 1e-3 if decoder == "TSception" else 5e-4,
          "weight_decay": 1e-4, "batch_size": 128,
          "max_epochs": 60, "min_epochs": 10, "patience": 8}
    seed = seed_from(20260926, "FACED", "crosssubject", args.arm, args.family, args.fold)
    seed_all(seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = make_model(args.source_root, decoder).to(device)
    counts = np.bincount(train_labels, minlength=2).astype(np.float32)
    weights = len(train_labels) / (2 * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                  weight_decay=hp["weight_decay"])
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=hp["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(seed), pin_memory=True, num_workers=0)
    best, best_epoch, best_state, stale = -1.0, 0, None, 0
    history = []
    for epoch in range(1, hp["max_epochs"] + 1):
        model.train()
        loss_values = []
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_values.append(float(loss.item()))
        score = score_validation(model, val_data, augmented, device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(loss_values)),
                        "selection_score": score})
        if score > best + 1e-8:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch % 5 == 0:
            print(f"[cross] {args.arm}/{args.family}/fold{args.fold} "
                  f"epoch={epoch} val={score:.4f} best={best:.4f}", flush=True)
        if epoch >= hp["min_epochs"] and stale >= hp["patience"]:
            break
    if best_state is None:
        raise RuntimeError("cross-subject training produced no checkpoint")
    model.load_state_dict(best_state)
    test_rows = {}
    for sid, (clean, _, labels, _) in test_data.items():
        logits = predict(model, clean, device)
        row = metrics(logits, labels)
        pred = logits.mean(axis=1).argmax(axis=1)
        majority = np.full_like(labels, np.bincount(labels, minlength=2).argmax())
        row["majority_macro_f1"] = float(f1_score(labels, majority, average="macro", zero_division=0))
        row["labels"] = labels.tolist()
        row["predictions"] = pred.tolist()
        test_rows[sid] = row
    payload = {
        "amendment_id": "emotion_faced_v1_crosssubject_development_20260926",
        "stage": "development_subject_disjoint", "arm": args.arm,
        "family": args.family, "endpoint": endpoint, "decoder": decoder,
        "fold": args.fold, "seed": seed, "train_subjects": train_ids,
        "validation_subjects": val_ids, "test_subjects": test_ids,
        "all_eligible_subjects": eligible, "excluded_subjects_class_counts": exclusions,
        "n_training_trials": int(len(train_labels)), "hyperparameters": hp,
        "best_epoch": best_epoch, "best_selection_score": best,
        "test_rows": test_rows, "history": history, "state_dict": best_state,
    }
    temp = output.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(output)
    manifest = {k: v for k, v in payload.items() if k not in {"history", "state_dict"}}
    manifest["status"] = "complete"
    (output.parent / f"fold{args.fold}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    mean_test = float(np.mean([r["macro_f1"] for r in test_rows.values()]))
    print(f"[cross] COMPLETE {args.arm}/{args.family}/fold{args.fold} "
          f"best_epoch={best_epoch} clean_test={mean_test:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--variant-root", type=Path, required=True)
    p.add_argument("--development-allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--arm", choices=("clean", "augmented"), required=True)
    p.add_argument("--family", choices=tuple(FAMILIES), required=True)
    p.add_argument("--fold", type=int, choices=range(4), required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
