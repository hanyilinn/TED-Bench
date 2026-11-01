#!/usr/bin/env python3
"""FACED development pilot preserving waveform amplitude with train-fold RMS."""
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

from run_emotion_faced_v1_decoder_pilot import FAMILIES, make_model, seed_all, seed_from
from run_emotion_faced_v1_fixed_epoch_dev import FIXED_EPOCHS


AMENDMENT = "emotion_faced_v1_train_scale_pilot_20260926"
CORRECTED_AMENDMENT = "emotion_faced_v1_corrected_train_scale_development_20260926"
PILOT = ("sub-000", "sub-001", "sub-041")


@torch.no_grad()
def predict_scaled(model, trials, scale, device):
    model.eval()
    flat = (trials / scale).reshape(-1, 1, 30, 512).astype(np.float32)
    outputs = []
    for start in range(0, len(flat), 128):
        x = torch.from_numpy(flat[start:start + 128]).to(device)
        outputs.append(model(x).detach().cpu().numpy())
    return np.concatenate(outputs).reshape(len(trials), 8, 2)


def run(args):
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    development = set(allocation["development_subjects"])
    allowed = development if args.scope == "corrected_full_development" else set(PILOT)
    if len(development) != 20 or args.subject not in allowed or args.subject not in development:
        raise RuntimeError("outside frozen development allocation")
    amendment_id = CORRECTED_AMENDMENT if args.scope == "corrected_full_development" else AMENDMENT
    stage = ("FACED corrected-cache full-development amplitude-scale screen"
             if args.scope == "corrected_full_development" else
             "FACED three-subject training-scale pilot")
    if args.scope == "corrected_full_development":
        manifest = json.loads((args.cache_root / f"{args.subject}.json").read_text(encoding="utf-8"))
        if (manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
                or manifest.get("status") != "complete"
                or manifest.get("edge_quality_gate_pass") is not True):
            raise RuntimeError("corrected-cache provenance or quality gate failed")
    endpoint, decoder, _ = FAMILIES[args.family]
    with np.load(args.cache_root / f"{args.subject}.npz", allow_pickle=False) as cache:
        clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(cache[f"labels_{endpoint}"], dtype=np.int64)
    if clean.shape != (28, 8, 30, 512) or labels.shape != (28,):
        raise RuntimeError("unexpected FACED late32 geometry")
    counts = np.bincount(labels, minlength=2)
    out = args.output_root / args.family / args.subject
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "summary.json"
    if counts.min() < 4:
        if args.scope != "corrected_full_development":
            raise RuntimeError("ineligible pilot subject")
        summary.write_text(json.dumps({
            "amendment_id": amendment_id, "status": "ineligible", "stage": stage,
            "family": args.family, "subject": args.subject,
            "class_counts": counts.tolist(),
            "reason": "fewer than four video trials in one class",
        }, indent=2) + "\n", encoding="utf-8")
        print(f"[train-scale] INELIGIBLE {args.family}/{args.subject}", flush=True)
        return
    if summary.exists():
        saved = json.loads(summary.read_text(encoding="utf-8"))
        if saved.get("status") == "complete" and saved.get("amendment_id") == amendment_id:
            print(f"[train-scale] skip {args.family}/{args.subject}", flush=True)
            return
    hp = {"lr": 1e-3 if decoder == "TSception" else 5e-4,
          "weight_decay": 1e-4, "batch_size": 64,
          "fixed_epochs": FIXED_EPOCHS[args.family]}
    split = StratifiedKFold(n_splits=4, shuffle=True,
                            random_state=20260926 + int(args.subject.split("-")[1]))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    pred = np.full(28, -1, dtype=np.int64)
    fold_rows = []
    for fold, (train_idx, test_idx) in enumerate(split.split(np.zeros(28), labels)):
        train_trials = clean[train_idx]
        train_labels = labels[train_idx]
        scale = float(np.sqrt(np.mean(train_trials.astype(np.float64) ** 2)))
        if not np.isfinite(scale) or scale < 1e-6:
            raise RuntimeError("invalid train-fold EEG RMS")
        train_x = (train_trials / scale).reshape(-1, 1, 30, 512).astype(np.float32)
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
        logits = predict_scaled(model, clean[test_idx], scale, device)
        fold_pred = logits.mean(axis=1).argmax(axis=1)
        if np.any(pred[test_idx] != -1):
            raise RuntimeError("overlapping outer-test trials")
        pred[test_idx] = fold_pred
        checkpoint = {"amendment_id": amendment_id, "family": args.family,
                      "subject": args.subject, "endpoint": endpoint,
                      "fold": fold, "train_idx": train_idx.tolist(),
                      "test_idx": test_idx.tolist(), "seed": seed,
                      "train_fold_rms_uv": scale, "hyperparameters": hp,
                      "test_predictions": fold_pred.tolist(),
                      "state_dict": {k: v.detach().cpu().clone()
                                     for k, v in model.state_dict().items()}}
        target = out / f"fold{fold}.pt"
        temp = target.with_suffix(".tmp")
        torch.save(checkpoint, temp)
        temp.replace(target)
        fold_rows.append({k: v for k, v in checkpoint.items() if k != "state_dict"})
        print(f"[train-scale] {args.family}/{args.subject}/fold{fold} "
              f"test_acc={accuracy_score(labels[test_idx], fold_pred):.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(pred == -1):
        raise RuntimeError("incomplete outer-test coverage")
    result = {"amendment_id": amendment_id, "status": "complete",
              "stage": stage,
              "family": args.family, "subject": args.subject,
              "endpoint": endpoint, "decoder": decoder,
              "class_counts": np.bincount(labels, minlength=2).tolist(),
              "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
              "accuracy": float(accuracy_score(labels, pred)),
              "labels": labels.tolist(), "predictions": pred.tolist(),
              "folds": fold_rows}
    summary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[train-scale] COMPLETE {args.family}/{args.subject} "
          f"macro_f1={result['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--family", choices=tuple(FAMILIES), required=True)
    p.add_argument("--scope", choices=("pilot", "corrected_full_development"), default="pilot")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(args)
