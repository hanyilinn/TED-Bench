#!/usr/bin/env python3
"""Four-cell FACED corrected-cache clean-waveform development factorial."""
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

from run_emotion_faced_v1_decoder_pilot import FAMILIES, make_model, norm, seed_all, seed_from
from run_emotion_faced_v1_fixed_epoch_dev import FIXED_EPOCHS


AMENDMENT = "emotion_faced_v1_corrected_clean_2x2_factorial_20260927"
CONFIGS = ("z_segment", "z_trial", "rms_segment", "rms_trial")
MASTER_SEED = 20260926


def scale_trials(trials: np.ndarray, normalizer: str, rms: float | None) -> np.ndarray:
    if normalizer == "z":
        return norm(trials)
    if rms is None or not np.isfinite(rms) or rms <= 1e-6:
        raise RuntimeError("invalid train-fold RMS")
    return (trials / rms).astype(np.float32)


@torch.no_grad()
def infer(model: nn.Module, trials: np.ndarray, normalizer: str,
          rms: float | None, device: torch.device) -> np.ndarray:
    model.eval()
    flat = scale_trials(trials, normalizer, rms).reshape(-1, 1, 30, 512)
    out = []
    for start in range(0, len(flat), 128):
        x = torch.from_numpy(flat[start:start + 128]).to(device)
        out.append(model(x).detach().cpu().numpy())
    return np.concatenate(out).reshape(len(trials), 8, 2)


def run(args: argparse.Namespace) -> None:
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    allowed = set(allocation["development_subjects"])
    if len(allowed) != 20 or args.subject not in allowed:
        raise RuntimeError("outside frozen FACED development allocation")
    cache_manifest = json.loads((args.cache_root / f"{args.subject}.json").read_text(encoding="utf-8"))
    if (cache_manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or cache_manifest.get("status") != "complete"
            or cache_manifest.get("edge_quality_gate_pass") is not True):
        raise RuntimeError("corrected FACED cache provenance/quality failed")
    endpoint, decoder, _ = FAMILIES[args.family]
    normalizer, supervision = args.config.split("_", 1)
    with np.load(args.cache_root / f"{args.subject}.npz", allow_pickle=False) as data:
        clean = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(data[f"labels_{endpoint}"], dtype=np.int64)
    if clean.shape != (28, 8, 30, 512) or labels.shape != (28,):
        raise RuntimeError("unexpected corrected FACED signal geometry")
    counts = np.bincount(labels, minlength=2)
    out_dir = args.output_root / args.config / args.family / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
        if (prior.get("amendment_id") != AMENDMENT or prior.get("config") != args.config
                or prior.get("family") != args.family or prior.get("subject") != args.subject
                or prior.get("cache_sha256") != cache_manifest["cache_sha256"]):
            raise RuntimeError("existing factorial output has mismatched provenance")
        if prior.get("status") in {"complete", "ineligible"}:
            print(f"[factorial] skip {args.config}/{args.family}/{args.subject}", flush=True)
            return
    base = {"amendment_id": AMENDMENT, "stage": "FACED corrected clean 2x2 development factorial",
            "config": args.config, "normalizer": normalizer, "supervision": supervision,
            "family": args.family, "subject": args.subject, "endpoint": endpoint,
            "decoder": decoder, "class_counts": counts.tolist(),
            "cache_sha256": cache_manifest["cache_sha256"]}
    if counts.min() < 4:
        summary_path.write_text(json.dumps({**base, "status": "ineligible",
                                            "reason": "fewer than four video trials in one class"}, indent=2) + "\n",
                                encoding="utf-8")
        print(f"[factorial] INELIGIBLE {args.config}/{args.family}/{args.subject}", flush=True)
        return
    hp = {"epochs": FIXED_EPOCHS[args.family], "lr": 1e-3 if decoder == "TSception" else 5e-4,
          "weight_decay": 1e-4, "batch_size_trials": 4}
    split = StratifiedKFold(n_splits=4, shuffle=True,
                            random_state=MASTER_SEED + int(args.subject.split("-")[1]))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    pred = np.full(28, -1, dtype=np.int64)
    folds = []
    for fold, (train_idx, test_idx) in enumerate(split.split(np.zeros(28), labels)):
        train = clean[train_idx]
        train_labels = labels[train_idx]
        rms = float(np.sqrt(np.mean(train.astype(np.float64) ** 2))) if normalizer == "rms" else None
        train_x = scale_trials(train, normalizer, rms).reshape(-1, 8, 1, 30, 512)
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
            batch_size=hp["batch_size_trials"], shuffle=True,
            generator=torch.Generator().manual_seed(seed), pin_memory=True, num_workers=0)
        for _ in range(hp["epochs"]):
            model.train()
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                segment_logits = model(batch_x.reshape(-1, 1, 30, 512))
                if supervision == "trial":
                    video_logits = segment_logits.reshape(len(batch_y), 8, 2).mean(dim=1)
                    loss = criterion(video_logits, batch_y)
                else:
                    loss = criterion(segment_logits, batch_y.repeat_interleave(8))
                loss.backward()
                optimizer.step()
        logits = infer(model, clean[test_idx], normalizer, rms, device)
        fold_pred = logits.mean(axis=1).argmax(axis=1)
        if np.any(pred[test_idx] != -1):
            raise RuntimeError("outer-test video overlap")
        pred[test_idx] = fold_pred
        checkpoint = {
            "amendment_id": AMENDMENT, "config": args.config, "family": args.family,
            "subject": args.subject, "fold": fold, "seed": seed,
            "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist(),
            "train_fold_rms_uv": rms, "hyperparameters": hp,
            "test_predictions": fold_pred.tolist(),
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        }
        target = out_dir / f"fold{fold}.pt"
        temp = target.with_suffix(".tmp")
        torch.save(checkpoint, temp)
        temp.replace(target)
        folds.append({k: v for k, v in checkpoint.items() if k != "state_dict"})
        print(f"[factorial] {args.config}/{args.family}/{args.subject}/fold{fold} "
              f"accuracy={accuracy_score(labels[test_idx], fold_pred):.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(pred < 0):
        raise RuntimeError("incomplete outer-test prediction coverage")
    result = {**base, "status": "complete", "hyperparameters": hp,
              "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
              "accuracy": float(accuracy_score(labels, pred)),
              "labels": labels.tolist(), "predictions": pred.tolist(), "folds": folds}
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[factorial] COMPLETE {args.config}/{args.family}/{args.subject} "
          f"macro_f1={result['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--family", choices=tuple(FAMILIES), required=True)
    p.add_argument("--config", choices=CONFIGS, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(args)
