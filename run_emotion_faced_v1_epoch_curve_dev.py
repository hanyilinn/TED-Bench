#!/usr/bin/env python3
"""Development-only FACED clean epoch trajectory with frozen checkpoints."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from run_emotion_faced_v1_decoder_pilot import FAMILIES, make_model, seed_all, seed_from
from run_emotion_faced_v1_factorial_clean_dev import infer, scale_trials


AMENDMENT = "emotion_faced_v1_corrected_epoch_curve_dev_20260927"
MASTER_SEED = 20260926


def write_json_atomic(path: Path, payload: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def run(args: argparse.Namespace) -> None:
    plan = json.loads(args.amendment.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if (plan.get("amendment_id") != AMENDMENT
            or plan.get("confirmation_access") is not False
            or subjects != list(dict.fromkeys(subjects))
            or len(subjects) != 20 or args.subject not in subjects
            or plan["epoch_multipliers"] != [1, 2, 4]):
        raise RuntimeError("amendment/allocation mismatch")
    endpoint, decoder, _ = FAMILIES[args.family]
    base_epochs = plan["base_epochs"][args.family]
    manifest = json.loads((args.cache_root / f"{args.subject}.json").read_text(encoding="utf-8"))
    if (manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or manifest.get("status") != "complete"
            or manifest.get("edge_quality_gate_pass") is not True):
        raise RuntimeError("corrected FACED cache quality/provenance failed")
    with np.load(args.cache_root / f"{args.subject}.npz", allow_pickle=False) as cache:
        clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(cache[f"labels_{endpoint}"], dtype=np.int64)
    if clean.shape != (28, 8, 30, 512) or labels.shape != (28,):
        raise RuntimeError("unexpected signal/label geometry")
    counts = np.bincount(labels, minlength=2)
    out_dir = args.output_root / args.family / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    base = {"amendment_id": AMENDMENT, "family": args.family,
            "endpoint": endpoint, "decoder": decoder, "subject": args.subject,
            "cache_sha256": manifest["cache_sha256"], "class_counts": counts.tolist()}
    if summary_path.exists():
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
        if any(prior.get(k) != v for k, v in base.items()):
            raise RuntimeError("existing epoch-curve output has mismatched provenance")
        if prior.get("status") in {"complete", "ineligible"}:
            print(f"[epoch] skip {args.family}/{args.subject}", flush=True)
            return
    if counts.min() < 4:
        write_json_atomic(summary_path, {**base, "status": "ineligible",
                                         "reason": "fewer than four videos in one class"})
        print(f"[epoch] INELIGIBLE {args.family}/{args.subject}", flush=True)
        return

    hp = {"base_epochs": base_epochs, "multipliers": [1, 2, 4],
          "lr": 1e-3 if decoder == "TSception" else 5e-4,
          "weight_decay": 1e-4, "batch_size_trials": 4,
          "normalizer": "z", "supervision": "segment"}
    split = StratifiedKFold(n_splits=4, shuffle=True,
                            random_state=MASTER_SEED + int(args.subject.split("-")[1]))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    all_predictions = {str(m): np.full(28, -1, dtype=np.int64) for m in (1, 2, 4)}
    folds = []
    for fold, (train_idx, test_idx) in enumerate(split.split(np.zeros(28), labels)):
        train = clean[train_idx]
        train_labels = labels[train_idx]
        train_x = scale_trials(train, "z", None).reshape(-1, 8, 1, 30, 512)
        seed = seed_from(MASTER_SEED, "FACED", args.family, args.subject, fold)
        seed_all(seed)
        model = make_model(args.source_root, decoder).to(device)
        train_counts = np.bincount(train_labels, minlength=2).astype(np.float32)
        weights = len(train_labels) / (2 * np.maximum(train_counts, 1))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                      weight_decay=hp["weight_decay"])
        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_labels)),
            batch_size=4, shuffle=True,
            generator=torch.Generator().manual_seed(seed), pin_memory=True, num_workers=0)
        losses = []
        fold_predictions = {}
        for epoch in range(1, 4 * base_epochs + 1):
            model.train()
            numerator = 0.0
            denominator = 0
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                segment_logits = model(batch_x.reshape(-1, 1, 30, 512))
                loss = criterion(segment_logits, batch_y.repeat_interleave(8))
                loss.backward()
                optimizer.step()
                numerator += float(loss.detach().cpu()) * len(batch_y)
                denominator += len(batch_y)
            losses.append(numerator / denominator)
            if epoch not in {base_epochs, 2 * base_epochs, 4 * base_epochs}:
                continue
            multiplier = str(epoch // base_epochs)
            logits = infer(model, clean[test_idx], "z", None, device)
            fold_pred = logits.mean(axis=1).argmax(axis=1)
            if np.any(all_predictions[multiplier][test_idx] != -1):
                raise RuntimeError("overlapping held-out videos")
            all_predictions[multiplier][test_idx] = fold_pred
            fold_predictions[multiplier] = fold_pred.tolist()
            checkpoint = {**base, "fold": fold, "epoch": epoch,
                          "multiplier": int(multiplier), "seed": seed,
                          "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist(),
                          "hyperparameters": hp, "test_predictions": fold_pred.tolist(),
                          "state_dict": {k: v.detach().cpu().clone()
                                         for k, v in model.state_dict().items()}}
            target = out_dir / f"fold{fold}_x{multiplier}.pt"
            temp = target.with_suffix(".tmp")
            torch.save(checkpoint, temp)
            temp.replace(target)
            print(f"[epoch] {args.family}/{args.subject}/fold{fold}/x{multiplier}", flush=True)
        folds.append({"fold": fold, "seed": seed, "train_idx": train_idx.tolist(),
                      "test_idx": test_idx.tolist(), "train_loss_by_epoch": losses,
                      "test_predictions": fold_predictions})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    for predictions in all_predictions.values():
        if np.any(predictions < 0):
            raise RuntimeError("incomplete held-out video coverage")
    result = {**base, "status": "complete", "hyperparameters": hp,
              "labels": labels.tolist(),
              "predictions": {m: v.tolist() for m, v in all_predictions.items()},
              "macro_f1": {m: float(f1_score(labels, v, average="macro", zero_division=0))
                           for m, v in all_predictions.items()},
              "folds": folds}
    write_json_atomic(summary_path, result)
    print(f"[epoch] COMPLETE {args.family}/{args.subject} {result['macro_f1']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--family", choices=tuple(FAMILIES), required=True)
    parser.add_argument("--device", default="cuda:0")
    parsed = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(parsed)
