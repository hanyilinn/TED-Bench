#!/usr/bin/env python3
"""Fixed-epoch FACED waveform decoder on fold-wise training-only ICA cache."""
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
from run_emotion_faced_v1_fixed_epoch_dev import FIXED_EPOCHS


AMENDMENT = "emotion_faced_v1_recording_ica_decoder_pilot_20260926"
PILOT = ("sub-000", "sub-001", "sub-041")


def run(args):
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    if (len(allocation["development_subjects"]) != 20 or
            args.subject not in PILOT or
            args.subject not in allocation["development_subjects"]):
        raise RuntimeError("outside frozen three-subject development pilot")
    endpoint, decoder, _ = FAMILIES[args.family]
    output_dir = args.output_root / args.family / args.subject
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        if saved.get("status") == "complete" and saved.get("amendment_id") == AMENDMENT:
            print(f"[recording-ica-decoder] skip {args.family}/{args.subject}", flush=True)
            return
    pred = np.full(28, -1, dtype=np.int64)
    labels_global = None
    fold_rows = []
    hp = {"lr": 1e-3 if decoder == "TSception" else 5e-4,
          "weight_decay": 1e-4, "batch_size": 64,
          "fixed_epochs": FIXED_EPOCHS[args.family]}
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for fold in range(4):
        folder = args.fold_cache_root / endpoint / args.subject
        manifest = json.loads((folder / f"fold{fold}.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "complete" or manifest.get("amendment_id") != AMENDMENT:
            raise RuntimeError("fold-wise ICA quality gate absent")
        with np.load(folder / f"fold{fold}.npz", allow_pickle=False) as data:
            clean = np.asarray(data["clean_segments_uv"], dtype=np.float32)
            labels = np.asarray(data["labels"], dtype=np.int64)
        if clean.shape != (28, 8, 30, 512) or labels.shape != (28,):
            raise RuntimeError("unexpected fold cache geometry")
        if labels_global is None:
            labels_global = labels
        elif not np.array_equal(labels, labels_global):
            raise RuntimeError("fold label mismatch")
        split = list(StratifiedKFold(n_splits=4, shuffle=True,
                                    random_state=20260926 + int(args.subject.split("-")[1]))
                     .split(np.zeros(28), labels))[fold]
        train_idx, test_idx = split
        if (manifest["train_idx"] != train_idx.tolist() or
                manifest["test_idx"] != test_idx.tolist() or
                set(train_idx) & set(test_idx)):
            raise RuntimeError("ICA/decoder outer-fold mismatch")
        train_trials = clean[train_idx]
        train_labels = labels[train_idx]
        train_x = norm(train_trials).reshape(-1, 1, 30, 512)
        train_y = np.repeat(train_labels, 8)
        seed = seed_from(20260926, "FACED", args.family, args.subject, fold)
        seed_all(seed)
        model = make_model(args.source_root, decoder).to(device)
        counts = np.bincount(train_labels, minlength=2).astype(np.float32)
        weights = len(train_labels) / (2 * np.maximum(counts, 1))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                      weight_decay=hp["weight_decay"])
        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
            batch_size=hp["batch_size"], shuffle=True,
            generator=torch.Generator().manual_seed(seed), pin_memory=True,
            num_workers=0)
        for _ in range(hp["fixed_epochs"]):
            model.train()
            for x, y in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
        logits = predict(model, clean[test_idx], device)
        fold_pred = logits.mean(axis=1).argmax(axis=1)
        if np.any(pred[test_idx] != -1):
            raise RuntimeError("overlapping outer-test trials")
        pred[test_idx] = fold_pred
        checkpoint = {"amendment_id": AMENDMENT, "family": args.family,
                      "subject": args.subject, "endpoint": endpoint,
                      "fold": fold, "train_idx": train_idx.tolist(),
                      "test_idx": test_idx.tolist(), "seed": seed,
                      "hyperparameters": hp, "test_predictions": fold_pred.tolist(),
                      "state_dict": {k: v.detach().cpu().clone()
                                     for k, v in model.state_dict().items()}}
        target = output_dir / f"fold{fold}.pt"
        temp = target.with_suffix(".tmp")
        torch.save(checkpoint, temp)
        temp.replace(target)
        fold_rows.append({k: v for k, v in checkpoint.items() if k != "state_dict"})
        print(f"[recording-ica-decoder] {args.family}/{args.subject}/fold{fold} "
              f"test_acc={accuracy_score(labels[test_idx], fold_pred):.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(pred == -1):
        raise RuntimeError("incomplete outer-test coverage")
    result = {"amendment_id": AMENDMENT, "status": "complete",
              "stage": "FACED three-subject recording-ICA decoder pilot",
              "family": args.family, "subject": args.subject,
              "endpoint": endpoint, "decoder": decoder,
              "class_counts": np.bincount(labels_global, minlength=2).tolist(),
              "macro_f1": float(f1_score(labels_global, pred, average="macro", zero_division=0)),
              "accuracy": float(accuracy_score(labels_global, pred)),
              "labels": labels_global.tolist(), "predictions": pred.tolist(),
              "folds": fold_rows}
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[recording-ica-decoder] COMPLETE {args.family}/{args.subject} "
          f"macro_f1={result['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--fold-cache-root", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", choices=PILOT, required=True)
    p.add_argument("--family", choices=tuple(FAMILIES), required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(args)
