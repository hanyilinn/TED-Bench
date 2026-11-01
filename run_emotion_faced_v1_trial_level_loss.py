#!/usr/bin/env python3
"""FACED development pilot: train waveform networks on trial-aggregated logits."""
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

from run_emotion_faced_v1_decoder_pilot import FAMILIES, make_model, norm, predict, seed_all, seed_from


PILOT = ("sub-000", "sub-001", "sub-041")
HP = {"TSception": {"epochs": 12, "lr": 1e-3},
      "DeepConvNet": {"epochs": 10, "lr": 5e-4}}


def run(args):
    allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
    development = set(allocation["development_subjects"])
    if len(development) != 20 or not set(PILOT) <= development:
        raise RuntimeError("unexpected FACED development allocation")
    if args.scope == "pilot":
        allowed = set(PILOT)
        amendment_id = "emotion_faced_v1_trial_level_waveform_loss_pilot_20260926"
        stage = "FACED development pilot only"
    elif args.scope in {"ts_full_development", "corrected_ts_full_development"}:
        allowed = development
        if args.scope == "corrected_ts_full_development":
            amendment_id = "emotion_faced_v1_corrected_ts_trial_loss_development_20260926"
            stage = "FACED corrected-cache TSception trial-loss development"
        else:
            amendment_id = "emotion_faced_v1_ts_trial_loss_full_dev_replication_20260926"
            stage = "FACED exploratory full-development TSception replication"
        if args.family not in {"V_TS", "A_TS"}:
            raise RuntimeError("full-development replication permits TSception only")
    else:
        allowed = set(PILOT)
        amendment_id = "emotion_faced_v1_dc_hybrid_loss_pilot_20260926"
        stage = "FACED development DeepConvNet hybrid-loss pilot"
        if args.family not in {"V_DC", "A_DC"}:
            raise RuntimeError("hybrid-loss pilot permits DeepConvNet only")
    if args.subject not in allowed:
        raise RuntimeError("subject outside allowed FACED development scope")
    endpoint, decoder, _ = FAMILIES[args.family]
    with np.load(args.cache_root / f"{args.subject}.npz", allow_pickle=False) as cache:
        clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(cache[f"labels_{endpoint}"], dtype=np.int64)
    if clean.shape != (28, 8, 30, 512) or labels.shape != (28,):
        raise RuntimeError("unexpected FACED cache geometry")
    counts = np.bincount(labels, minlength=2)
    out_dir = args.output_root / args.family / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if counts.min() < 4:
        if args.scope == "pilot":
            raise RuntimeError("pilot target subject ineligible for fourfold CV")
        summary_path.write_text(json.dumps({
            "status": "ineligible", "amendment_id": amendment_id, "stage": stage,
            "subject": args.subject, "family": args.family,
            "class_counts": counts.tolist(),
            "reason": "fewer than four video trials in one class",
        }, indent=2) + "\n", encoding="utf-8")
        print(f"[trial] INELIGIBLE {args.family}/{args.subject}", flush=True)
        return
    if summary_path.exists():
        old = json.loads(summary_path.read_text(encoding="utf-8"))
        if old.get("status") == "complete":
            print(f"[trial] skip complete {args.family}/{args.subject}", flush=True)
            return
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    splits = StratifiedKFold(n_splits=4, shuffle=True,
                             random_state=20260926 + int(args.subject.split("-")[1]))
    pred = np.full(28, -1, dtype=np.int64)
    folds = []
    hp = ({"epochs": 12, "lr": 2e-4, "weight_decay": 1e-3}
          if args.scope == "dc_hybrid_pilot" else
          {**HP[decoder], "weight_decay": 1e-4})
    for fold, (train_idx, test_idx) in enumerate(splits.split(np.zeros(28), labels)):
        seed = seed_from(20260926, "FACED", "trial_level_loss", args.family, args.subject, fold)
        seed_all(seed)
        model = make_model(args.source_root, decoder).to(device)
        train_x = norm(clean[train_idx]).reshape(-1, 8, 1, 30, 512)
        train_y = labels[train_idx]
        train_counts = np.bincount(train_y, minlength=2).astype(np.float32)
        weights = len(train_y) / (2 * np.maximum(train_counts, 1))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                      weight_decay=hp["weight_decay"])
        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
            batch_size=4, shuffle=True,
            generator=torch.Generator().manual_seed(seed), pin_memory=True, num_workers=0)
        history = []
        for epoch in range(1, hp["epochs"] + 1):
            model.train()
            losses = []
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                segment_logits = model(batch_x.reshape(-1, 1, 30, 512))
                trial_logits = segment_logits.reshape(len(batch_y), 8, 2).mean(dim=1)
                trial_loss = criterion(trial_logits, batch_y)
                if args.scope == "dc_hybrid_pilot":
                    segment_loss = criterion(segment_logits, batch_y.repeat_interleave(8))
                    loss = 0.5 * trial_loss + 0.5 * segment_loss
                else:
                    loss = trial_loss
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
            history.append(float(np.mean(losses)))
        logits = predict(model, clean[test_idx], device)
        fold_pred = logits.mean(axis=1).argmax(axis=1)
        if np.any(pred[test_idx] != -1):
            raise RuntimeError("outer test overlap")
        pred[test_idx] = fold_pred
        fold_payload = {
            "amendment_id": amendment_id,
            "family": args.family, "subject": args.subject, "fold": fold,
            "seed": seed, "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist(),
            "hyperparameters": {"epochs": hp["epochs"], "lr": hp["lr"],
                                "batch_size_trials": 4,
                                "weight_decay": hp["weight_decay"],
                                "loss_mode": ("hybrid_equal" if args.scope == "dc_hybrid_pilot"
                                              else "trial_only")},
            "train_losses": history, "test_predictions": fold_pred.tolist(),
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        }
        target = out_dir / f"fold{fold}.pt"
        temp = target.with_suffix(".tmp")
        torch.save(fold_payload, temp)
        temp.replace(target)
        folds.append({k: v for k, v in fold_payload.items() if k != "state_dict"})
        print(f"[trial] {args.family}/{args.subject}/fold{fold} "
              f"acc={accuracy_score(labels[test_idx], fold_pred):.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(pred < 0):
        raise RuntimeError("incomplete outer-test coverage")
    majority = np.full_like(labels, counts.argmax())
    summary = {
        "status": "complete", "stage": stage,
        "amendment_id": amendment_id,
        "subject": args.subject, "family": args.family, "endpoint": endpoint,
        "decoder": decoder, "class_counts": counts.tolist(),
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, pred)),
        "majority_macro_f1": float(f1_score(labels, majority, average="macro", zero_division=0)),
        "labels": labels.tolist(), "predictions": pred.tolist(), "folds": folds,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[trial] COMPLETE {args.family}/{args.subject} macro_f1={summary['macro_f1']:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--development-allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--family", choices=tuple(FAMILIES), required=True)
    p.add_argument("--scope", choices=("pilot", "ts_full_development", "corrected_ts_full_development", "dc_hybrid_pilot"),
                   default="pilot")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
