#!/usr/bin/env python3
"""FACED development-only rating-margin soft-supervision clean screen."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from run_emotion_faced_v1_decoder_pilot import FAMILIES, make_model, seed_all, seed_from
from run_emotion_faced_v1_factorial_clean_dev import infer, scale_trials


AMENDMENT = "emotion_faced_v1_soft_margin_dev_20260927"
MASTER_SEED = 20260926
BASE_EPOCHS = {"V_TS": 8, "A_TS": 7, "V_DC": 6, "A_DC": 6}


def write_json_atomic(path: Path, payload: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def soft_weighted_ce(logits: torch.Tensor, targets: torch.Tensor,
                     class_weights: torch.Tensor) -> torch.Tensor:
    """Expected-weight CE; exactly hard CE for one-hot q (up to roundoff)."""
    weighted = targets * class_weights[None, :]
    numerator = -(weighted * F.log_softmax(logits, dim=1)).sum()
    denominator = weighted.sum()
    if not bool(torch.isfinite(denominator)) or denominator.item() <= 0:
        raise RuntimeError("invalid soft CE denominator")
    return numerator / denominator


def run(args: argparse.Namespace) -> None:
    plan = json.loads(args.amendment.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if (plan.get("amendment_id") != AMENDMENT or plan.get("confirmation_access") is not False
            or plan.get("reserve_access") is not False or len(subjects) != 20
            or len(set(subjects)) != 20 or args.subject not in subjects):
        raise RuntimeError("frozen plan/allocation mismatch")
    endpoint, decoder, _ = FAMILIES[args.family]
    manifest = json.loads((args.cache_root / f"{args.subject}.json").read_text(encoding="utf-8"))
    if (manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or manifest.get("status") != "complete"
            or manifest.get("edge_quality_gate_pass") is not True):
        raise RuntimeError("corrected cache provenance/quality failed")
    with np.load(args.cache_root / f"{args.subject}.npz", allow_pickle=False) as cache:
        clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(cache[f"labels_{endpoint}"], dtype=np.int64)
        ratings = np.asarray(cache[f"ratings_{endpoint}"], dtype=np.float32)
    if clean.shape != (28, 8, 30, 512) or labels.shape != (28,) or ratings.shape != (28,):
        raise RuntimeError("unexpected cache geometry")
    if not np.all(np.isfinite(clean)) or not np.all(np.isfinite(ratings)):
        raise RuntimeError("nonfinite signal or rating")
    if not np.array_equal((ratings >= 3.5).astype(np.int64), labels):
        raise RuntimeError("rating/hard-label mismatch")
    q1 = np.clip(0.5 + (ratings.astype(np.float64) - 3.5), 0.0, 1.0)
    soft = np.stack([1.0 - q1, q1], axis=1).astype(np.float32)
    counts = np.bincount(labels, minlength=2)
    baseline_path = args.baseline_root / args.family / args.subject / "summary.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if (baseline.get("amendment_id") != "emotion_faced_v1_corrected_epoch_curve_dev_20260927"
            or baseline.get("family") != args.family or baseline.get("subject") != args.subject
            or baseline.get("cache_sha256") != manifest["cache_sha256"]
            or baseline.get("class_counts") != counts.tolist()):
        raise RuntimeError("archived paired hard-label control mismatch")
    base = {"amendment_id": AMENDMENT, "family": args.family,
            "endpoint": endpoint, "decoder": decoder, "subject": args.subject,
            "cache_sha256": manifest["cache_sha256"], "class_counts": counts.tolist(),
            "baseline_amendment_id": baseline["amendment_id"]}
    out_dir = args.output_root / args.family / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
        if any(prior.get(key) != value for key, value in base.items()):
            raise RuntimeError("existing output provenance differs")
        if prior.get("status") in {"complete", "ineligible"}:
            print(f"[soft-margin] skip {args.family}/{args.subject}", flush=True)
            return
    if counts.min() < 4:
        if baseline.get("status") != "ineligible":
            raise RuntimeError("eligibility differs from baseline")
        write_json_atomic(summary_path, {**base, "status": "ineligible",
                                         "reason": "fewer than four videos in one class"})
        print(f"[soft-margin] INELIGIBLE {args.family}/{args.subject}", flush=True)
        return
    if baseline.get("status") != "complete" or baseline.get("labels") != labels.tolist():
        raise RuntimeError("baseline labels/status mismatch")

    epochs = 2 * BASE_EPOCHS[args.family]
    hp = {"epochs": epochs, "lr": 1e-3 if decoder == "TSception" else 5e-4,
          "weight_decay": 1e-4, "batch_size_trials": 4,
          "normalizer": "z", "supervision": "segment", "soft_margin_width": 0.5}
    if baseline["hyperparameters"]["base_epochs"] != BASE_EPOCHS[args.family]:
        raise RuntimeError("baseline epoch count differs")
    split = StratifiedKFold(n_splits=4, shuffle=True,
                            random_state=MASTER_SEED + int(args.subject.split("-")[1]))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    predictions = np.full(28, -1, dtype=np.int64)
    folds = []
    for fold, (train_idx, test_idx) in enumerate(split.split(np.zeros(28), labels)):
        control_fold = baseline["folds"][fold]
        if (control_fold["train_idx"] != train_idx.tolist()
                or control_fold["test_idx"] != test_idx.tolist()):
            raise RuntimeError("paired video fold differs")
        train_x = scale_trials(clean[train_idx], "z", None).reshape(-1, 8, 1, 30, 512)
        train_q = soft[train_idx]
        train_labels = labels[train_idx]
        seed = seed_from(MASTER_SEED, "FACED", args.family, args.subject, fold)
        if seed != control_fold["seed"]:
            raise RuntimeError("paired model seed differs")
        seed_all(seed)
        model = make_model(args.source_root, decoder).to(device)
        train_counts = np.bincount(train_labels, minlength=2).astype(np.float32)
        weights = torch.tensor(len(train_labels) / (2 * np.maximum(train_counts, 1)),
                               dtype=torch.float32, device=device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                      weight_decay=hp["weight_decay"])
        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_q)),
            batch_size=4, shuffle=True,
            generator=torch.Generator().manual_seed(seed), pin_memory=True, num_workers=0)
        losses = []
        for _ in range(epochs):
            model.train()
            numerator, denominator = 0.0, 0
            for batch_x, batch_q in loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_q = batch_q.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch_x.reshape(-1, 1, 30, 512))
                loss = soft_weighted_ce(logits, batch_q.repeat_interleave(8, dim=0), weights)
                loss.backward()
                optimizer.step()
                numerator += float(loss.detach().cpu()) * len(batch_q)
                denominator += len(batch_q)
            losses.append(numerator / denominator)
        logits = infer(model, clean[test_idx], "z", None, device)
        fold_pred = logits.mean(axis=1).argmax(axis=1)
        if np.any(predictions[test_idx] != -1):
            raise RuntimeError("held-out video overlap")
        predictions[test_idx] = fold_pred
        checkpoint = {**base, "fold": fold, "seed": seed,
                      "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist(),
                      "hyperparameters": hp, "test_predictions": fold_pred.tolist(),
                      "state_dict": {k: v.detach().cpu().clone()
                                     for k, v in model.state_dict().items()}}
        target = out_dir / f"fold{fold}.pt"
        temp = target.with_suffix(".tmp")
        torch.save(checkpoint, temp)
        temp.replace(target)
        folds.append({"fold": fold, "seed": seed, "train_idx": train_idx.tolist(),
                      "test_idx": test_idx.tolist(), "train_loss_by_epoch": losses,
                      "test_predictions": fold_pred.tolist()})
        print(f"[soft-margin] {args.family}/{args.subject}/fold{fold}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(predictions < 0):
        raise RuntimeError("incomplete test coverage")
    score = float(f1_score(labels, predictions, average="macro", zero_division=0))
    result = {**base, "status": "complete", "hyperparameters": hp,
              "labels": labels.tolist(), "ratings": ratings.tolist(),
              "soft_targets": soft[:, 1].tolist(),
              "predictions": predictions.tolist(), "macro_f1": score,
              "baseline_2x_macro_f1": baseline["macro_f1"]["2"],
              "paired_delta": score - baseline["macro_f1"]["2"],
              "folds": folds}
    write_json_atomic(summary_path, result)
    print(f"[soft-margin] COMPLETE {args.family}/{args.subject} "
          f"F1={score:.4f} delta={result['paired_delta']:+.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--family", choices=tuple(FAMILIES), required=True)
    parser.add_argument("--device", default="cuda:0")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(parser.parse_args())
