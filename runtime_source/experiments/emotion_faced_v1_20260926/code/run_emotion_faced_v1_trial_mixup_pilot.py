#!/usr/bin/env python3
"""Fold-safe, trial-level mixup clean-carrier pilot on seen FACED development EEG."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from run_emotion_faced_v1_decoder_pilot import FAMILIES, make_model, seed_all, seed_from
from run_emotion_faced_v1_factorial_clean_dev import infer, scale_trials
from run_emotion_faced_v1_fixed_epoch_dev import FIXED_EPOCHS


AMENDMENT = "emotion_faced_v1_trial_mixup_pilot_20260927"
MASTER_SEED = 20260926
ALPHA = 0.2


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def weighted_soft_ce(logits: torch.Tensor, target: torch.Tensor,
                     weights: torch.Tensor) -> torch.Tensor:
    """Match PyTorch weighted hard CE exactly when targets are one-hot."""
    if logits.ndim != 2 or logits.shape[1] != 2 or target.shape != logits.shape:
        raise RuntimeError("mixup loss geometry changed")
    weighted = target * weights[None, :]
    return -(weighted * F.log_softmax(logits, dim=1)).sum() / weighted.sum()


def mixed_batch(batch_idx: torch.Tensor, all_x: torch.Tensor,
                labels: np.ndarray, rng: np.random.Generator,
                device: torch.device, alpha: float = ALPHA):
    """Sample partners exclusively from the outer-training fold."""
    ids = batch_idx.cpu().numpy().astype(np.int64)
    partner = np.array([rng.choice(np.flatnonzero(labels != labels[i])) for i in ids],
                       dtype=np.int64)
    lam = rng.beta(alpha, alpha, size=len(ids)).astype(np.float32)
    if not np.all(labels[ids] != labels[partner]):
        raise RuntimeError("mixup partner not opposite class")
    x = all_x[batch_idx.to(device)]
    other = all_x[torch.from_numpy(partner).to(device)]
    coefficient = torch.from_numpy(lam).to(device).view(-1, 1, 1, 1, 1)
    mixed = coefficient * x + (1 - coefficient) * other
    targets = np.zeros((len(ids), 2), dtype=np.float32)
    targets[np.arange(len(ids)), labels[ids]] += lam
    targets[np.arange(len(ids)), labels[partner]] += 1 - lam
    if not np.allclose(targets.sum(axis=1), 1, atol=1e-6):
        raise RuntimeError("mixup targets invalid")
    return mixed, torch.from_numpy(targets).to(device), partner, lam


def run(args: argparse.Namespace) -> None:
    plan = json.loads(args.amendment.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    if (plan.get("amendment_id") != AMENDMENT
            or plan.get("status") != "fixed_before_pilot_outcomes"
            or plan.get("confirmation_access") is not False
            or plan.get("reserve_access") is not False
            or plan.get("families") != ["V_TS", "A_TS", "V_DC", "A_DC"]
            or len(allocation["development_subjects"]) != 20
            or args.subject not in plan["development_subjects"]
            or args.subject not in allocation["development_subjects"]):
        raise RuntimeError("amendment/development allocation mismatch")
    endpoint, decoder, _ = FAMILIES[args.family]
    manifest = json.loads((args.cache_root / f"{args.subject}.json").read_text(encoding="utf-8"))
    if (manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or manifest.get("status") != "complete"
            or manifest.get("edge_quality_gate_pass") is not True):
        raise RuntimeError("corrected cache provenance or quality failed")
    with np.load(args.cache_root / f"{args.subject}.npz", allow_pickle=False) as cache:
        clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(cache[f"labels_{endpoint}"], dtype=np.int64)
    if (clean.shape != (28, 8, 30, 512) or labels.shape != (28,)
            or not np.isfinite(clean).all()):
        raise RuntimeError("FACED waveform or label geometry changed")
    counts = np.bincount(labels, minlength=2)
    if counts.min() < 4:
        raise RuntimeError("fixed pilot participant no longer eligible")
    out_dir = args.output_root / args.family / args.subject
    result_path = out_dir / "summary.json"
    base = {"amendment_id": AMENDMENT, "family": args.family,
            "endpoint": endpoint, "decoder": decoder, "subject": args.subject,
            "cache_sha256": manifest["cache_sha256"], "class_counts": counts.tolist(),
            "confirmation_access": False, "reserve_access": False}
    if result_path.exists():
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        if any(previous.get(k) != value for k, value in base.items()):
            raise RuntimeError("existing result has different provenance")
        if previous.get("status") == "complete":
            print(f"[mixup] SKIP {args.family}/{args.subject}", flush=True)
            return

    epochs = 2 * FIXED_EPOCHS[args.family]
    hp = {"epochs": epochs, "lr": 1e-3 if decoder == "TSception" else 5e-4,
          "weight_decay": 1e-4, "batch_size_trials": 4,
          "normalizer": "z", "mixup_alpha": ALPHA,
          "partner": "uniform opposite class in outer train videos",
          "loss": "class-weighted soft segment cross-entropy"}
    split = StratifiedKFold(n_splits=4, shuffle=True,
                            random_state=MASTER_SEED + int(args.subject.split("-")[1]))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    predictions = np.full(28, -1, dtype=np.int64)
    fold_records = []
    for fold, (train_idx, test_idx) in enumerate(split.split(np.zeros(28), labels)):
        if set(train_idx) & set(test_idx) or len(train_idx) != 21 or len(test_idx) != 7:
            raise RuntimeError("video-disjoint outer fold changed")
        train_labels = labels[train_idx]
        train_x = scale_trials(clean[train_idx], "z", None).reshape(21, 8, 1, 30, 512)
        all_x = torch.from_numpy(train_x).to(device)
        seed = seed_from(MASTER_SEED, "FACED", args.family, args.subject, fold)
        mix_seed = seed_from(MASTER_SEED, "mixup", args.family, args.subject, fold)
        seed_all(seed)
        rng = np.random.default_rng(mix_seed)
        model = make_model(args.source_root, decoder).to(device)
        train_counts = np.bincount(train_labels, minlength=2).astype(np.float32)
        weights = torch.tensor(len(train_labels) / (2 * train_counts), device=device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                      weight_decay=hp["weight_decay"])
        loader = DataLoader(TensorDataset(torch.arange(21)), batch_size=4, shuffle=True,
                            generator=torch.Generator().manual_seed(seed), num_workers=0)
        mix_count = 0
        for _ in range(epochs):
            model.train()
            for (batch_idx,) in loader:
                batch_x, soft_y, _, _ = mixed_batch(
                    batch_idx, all_x, train_labels, rng, device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch_x.reshape(-1, 1, 30, 512))
                loss = weighted_soft_ce(logits, soft_y.repeat_interleave(8, dim=0), weights)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite mixup loss")
                loss.backward()
                optimizer.step()
                mix_count += len(batch_idx)
        logits = infer(model, clean[test_idx], "z", None, device)
        heldout_pred = logits.mean(axis=1).argmax(axis=1)
        if np.any(predictions[test_idx] != -1):
            raise RuntimeError("overlapping held-out videos")
        predictions[test_idx] = heldout_pred
        checkpoint = {**base, "fold": fold, "seed": seed, "mix_seed": mix_seed,
                      "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist(),
                      "hyperparameters": hp, "mix_count": mix_count,
                      "test_predictions": heldout_pred.tolist(),
                      "state_dict": {k: value.detach().cpu().clone()
                                     for k, value in model.state_dict().items()}}
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f"fold{fold}.pt"
        temporary = target.with_suffix(".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(target)
        fold_records.append({key: value for key, value in checkpoint.items()
                             if key != "state_dict"})
        print(f"[mixup] {args.family}/{args.subject}/fold{fold}", flush=True)
        del model, all_x
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(predictions < 0):
        raise RuntimeError("incomplete held-out-video coverage")
    result = {**base, "status": "complete", "hyperparameters": hp,
              "labels": labels.tolist(), "predictions": predictions.tolist(),
              "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
              "folds": fold_records}
    write_json_atomic(result_path, result)
    print(f"[mixup] COMPLETE {args.family}/{args.subject} F1={result['macro_f1']:.4f}", flush=True)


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
    arguments = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(arguments)
