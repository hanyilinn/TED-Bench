#!/usr/bin/env python3
"""FACED corrected-cache 8/16-second clean video-trial waveform decoders."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from run_emotion_faced_v1_decoder_pilot import FAMILIES, norm, seed_all, seed_from
from run_emotion_faced_v1_fixed_epoch_dev import FIXED_EPOCHS


AMENDMENT = "emotion_faced_v1_corrected_window_length_development_20260927"
WINDOWS = (8, 16)
MASTER_SEED = 20260926


def views_from_corrected(segments: np.ndarray, seconds: int) -> np.ndarray:
    if segments.shape != (28, 8, 30, 512):
        raise RuntimeError("unexpected corrected video-segment geometry")
    full = segments.transpose(0, 2, 1, 3).reshape(28, 30, 4096)
    restored = full.reshape(28, 30, 8, 512).transpose(0, 2, 1, 3)
    if not np.array_equal(restored, segments):
        raise RuntimeError("corrected video reconstruction not exact")
    n_windows = 32 // seconds
    n_time = 128 * seconds
    views = full.reshape(28, 30, n_windows, n_time).transpose(0, 2, 1, 3)
    if views.shape != (28, n_windows, 30, n_time) or not np.isfinite(views).all():
        raise RuntimeError("invalid contiguous FACED window geometry/finiteness")
    return views


def make_window_model(source_root: Path, decoder: str, n_time: int) -> nn.Module:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source_root))
    if decoder == "TSception":
        from networks import TSception
        return TSception(num_classes=2, input_size=(1, 30, n_time),
                         sampling_rate=128, num_T=15, num_S=15,
                         hidden=32, dropout_rate=0.5)
    from baselines import deepConvNet
    return deepConvNet(nChan=30, nTime=n_time, nClass=2, dropoutP=0.25)


@torch.no_grad()
def infer(model: nn.Module, trials: np.ndarray, n_time: int,
          n_windows: int, device: torch.device) -> np.ndarray:
    model.eval()
    flat = norm(trials).reshape(-1, 1, 30, n_time)
    out = []
    for start in range(0, len(flat), 128):
        x = torch.from_numpy(flat[start:start + 128]).to(device)
        out.append(model(x).detach().cpu().numpy())
    return np.concatenate(out).reshape(len(trials), n_windows, 2)


def run(args: argparse.Namespace) -> None:
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    allowed = set(allocation["development_subjects"])
    if len(allowed) != 20 or args.subject not in allowed:
        raise RuntimeError("outside frozen FACED development allocation")
    manifest = json.loads((args.cache_root / f"{args.subject}.json").read_text(encoding="utf-8"))
    if (manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or manifest.get("status") != "complete"
            or manifest.get("edge_quality_gate_pass") is not True):
        raise RuntimeError("corrected-cache provenance/quality gate failed")
    endpoint, decoder, _ = FAMILIES[args.family]
    with np.load(args.cache_root / f"{args.subject}.npz", allow_pickle=False) as data:
        segments = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(data[f"labels_{endpoint}"], dtype=np.int64)
    if labels.shape != (28,):
        raise RuntimeError("unexpected FACED label geometry")
    views = views_from_corrected(segments, args.seconds)
    n_windows = 32 // args.seconds
    n_time = 128 * args.seconds
    counts = np.bincount(labels, minlength=2)
    out_dir = args.output_root / f"{args.seconds}s" / args.family / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
        if (prior.get("amendment_id") != AMENDMENT or prior.get("seconds") != args.seconds
                or prior.get("family") != args.family or prior.get("subject") != args.subject
                or prior.get("cache_sha256") != manifest["cache_sha256"]):
            raise RuntimeError("existing window-length output provenance mismatch")
        if prior.get("status") in {"complete", "ineligible"}:
            print(f"[window] skip {args.seconds}s/{args.family}/{args.subject}", flush=True)
            return
    base = {"amendment_id": AMENDMENT,
            "stage": "FACED corrected-cache window-length development clean screen",
            "seconds": args.seconds, "n_windows": n_windows, "n_time": n_time,
            "family": args.family, "subject": args.subject, "endpoint": endpoint,
            "decoder": decoder, "class_counts": counts.tolist(),
            "cache_sha256": manifest["cache_sha256"]}
    if counts.min() < 4:
        summary_path.write_text(json.dumps({**base, "status": "ineligible",
                                            "reason": "fewer than four video trials in one class"}, indent=2) + "\n",
                                encoding="utf-8")
        print(f"[window] INELIGIBLE {args.seconds}s/{args.family}/{args.subject}", flush=True)
        return
    hp = {"epochs": FIXED_EPOCHS[args.family],
          "lr": 1e-3 if decoder == "TSception" else 5e-4,
          "weight_decay": 1e-4, "batch_size_trials": 4,
          "supervision": "trial_mean_logit"}
    split = StratifiedKFold(n_splits=4, shuffle=True,
                            random_state=MASTER_SEED + int(args.subject.split("-")[1]))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    pred = np.full(28, -1, dtype=np.int64)
    folds = []
    for fold, (train_idx, test_idx) in enumerate(split.split(np.zeros(28), labels)):
        seed = seed_from(MASTER_SEED, "FACED", args.family, args.subject, fold)
        seed_all(seed)
        model = make_window_model(args.source_root, decoder, n_time).to(device)
        train_x = norm(views[train_idx]).reshape(-1, n_windows, 1, 30, n_time)
        train_y = labels[train_idx]
        train_counts = np.bincount(train_y, minlength=2).astype(np.float32)
        weights = len(train_y) / (2 * np.maximum(train_counts, 1))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                      weight_decay=hp["weight_decay"])
        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
            batch_size=hp["batch_size_trials"], shuffle=True,
            generator=torch.Generator().manual_seed(seed), pin_memory=True, num_workers=0)
        for _ in range(hp["epochs"]):
            model.train()
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                segment_logits = model(batch_x.reshape(-1, 1, 30, n_time))
                video_logits = segment_logits.reshape(len(batch_y), n_windows, 2).mean(dim=1)
                loss = criterion(video_logits, batch_y)
                loss.backward()
                optimizer.step()
        logits = infer(model, views[test_idx], n_time, n_windows, device)
        fold_pred = logits.mean(axis=1).argmax(axis=1)
        if np.any(pred[test_idx] != -1):
            raise RuntimeError("outer-test video overlap")
        pred[test_idx] = fold_pred
        checkpoint = {"amendment_id": AMENDMENT, "seconds": args.seconds,
                      "family": args.family, "subject": args.subject,
                      "fold": fold, "seed": seed,
                      "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist(),
                      "hyperparameters": hp, "test_predictions": fold_pred.tolist(),
                      "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        target = out_dir / f"fold{fold}.pt"
        temp = target.with_suffix(".tmp")
        torch.save(checkpoint, temp)
        temp.replace(target)
        folds.append({k: v for k, v in checkpoint.items() if k != "state_dict"})
        print(f"[window] {args.seconds}s/{args.family}/{args.subject}/fold{fold} "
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
    print(f"[window] COMPLETE {args.seconds}s/{args.family}/{args.subject} "
          f"macro_f1={result['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--family", choices=tuple(FAMILIES), required=True)
    p.add_argument("--seconds", type=int, choices=WINDOWS, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(args)
