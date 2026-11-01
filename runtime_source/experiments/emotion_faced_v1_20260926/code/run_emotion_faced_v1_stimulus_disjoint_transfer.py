#!/usr/bin/env python3
"""FACED development pilot: other-subject pretraining without test-video identity overlap."""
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


MASTER_SEED = 20260926
PILOT = ("sub-000", "sub-001", "sub-041")


def load_subject(cache_root: Path, sid: str, endpoint: str):
    with np.load(cache_root / f"{sid}.npz", allow_pickle=False) as data:
        clean = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(data[f"labels_{endpoint}"], dtype=np.int64)
    meta = json.loads((cache_root / f"{sid}.json").read_text(encoding="utf-8"))
    videos = np.asarray([int(row["video_index"]) for row in meta["video_windows"]], dtype=np.int64)
    if clean.shape != (28, 8, 30, 512) or labels.shape != (28,) or videos.shape != (28,):
        raise RuntimeError(f"invalid cache geometry for {sid}")
    windows = meta["video_windows"]
    event_rate = float(meta["event_sample_rate_hz"])
    early_bounds = all(
        int(row["zarr_start_sample_250hz"]) -
        int(round(int(row["onset_sample_original_rate"]) * 250.0 / event_rate)) == 500
        for row in windows)
    if (set(videos.tolist()) != set(range(1, 29)) or not early_bounds or
            meta.get("window_mode", "early32") != "early32"):
        raise RuntimeError(f"video identity or early32 window mismatch for {sid}")
    return clean, labels, videos


def train_epochs(model, trials, labels, device, seed, epochs, lr, batch_size):
    x = norm(trials).reshape(-1, 1, 30, 512)
    y = np.repeat(labels, 8)
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = len(labels) / (2 * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), pin_memory=True, num_workers=0)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        history.append(float(np.mean(losses)))
    return history, counts.astype(int).tolist()


def run(args):
    allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
    development = sorted(allocation["development_subjects"])
    if len(development) != 20 or len(set(development)) != 20 or args.subject not in PILOT:
        raise RuntimeError("subject outside frozen FACED development transfer pilot")
    if not set(PILOT) <= set(development):
        raise RuntimeError("pilot not contained in development allocation")
    endpoint, decoder, _ = FAMILIES[args.family]
    target_clean, target_labels, target_videos = load_subject(args.cache_root, args.subject, endpoint)
    target_counts = np.bincount(target_labels, minlength=2)
    if target_counts.min() < 4:
        raise RuntimeError("pilot target not eligible for fourfold evaluation")
    other = {sid: load_subject(args.cache_root, sid, endpoint)
             for sid in development if sid != args.subject}
    out_dir = args.output_root / args.family / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        old = json.loads(summary_path.read_text(encoding="utf-8"))
        if old.get("status") == "complete":
            print(f"[transfer] skip complete {args.family}/{args.subject}", flush=True)
            return
    seed_base = seed_from(MASTER_SEED, "FACED", "stimulus_disjoint_transfer", args.family, args.subject)
    splits = StratifiedKFold(n_splits=4, shuffle=True,
                             random_state=MASTER_SEED + int(args.subject.split("-")[1]))
    prediction = np.full(28, -1, dtype=np.int64)
    folds = []
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for fold, (train_idx, test_idx) in enumerate(splits.split(np.zeros(28), target_labels)):
        forbidden_videos = set(target_videos[test_idx].tolist())
        source_trials, source_labels, source_video_ids, source_subjects = [], [], [], []
        for sid, (trials, labels, videos) in other.items():
            allowed = np.asarray([i for i, video in enumerate(videos)
                                  if int(video) not in forbidden_videos], dtype=np.int64)
            if len(allowed) != 28 - len(forbidden_videos):
                raise RuntimeError(f"source video exclusion mismatch for {sid}")
            source_trials.append(trials[allowed])
            source_labels.append(labels[allowed])
            source_video_ids.extend(videos[allowed].tolist())
            source_subjects.extend([sid] * len(allowed))
        if forbidden_videos & set(source_video_ids) or args.subject in source_subjects:
            raise RuntimeError("test-video identity or subject leakage into pretraining")
        seed = seed_base + fold
        seed_all(seed)
        model = make_model(args.source_root, decoder).to(device)
        pretrained_trials = np.concatenate(source_trials)
        pretrained_labels = np.concatenate(source_labels)
        pretrain_losses, pretrain_counts = train_epochs(
            model, pretrained_trials, pretrained_labels, device, seed, 12,
            5e-4 if decoder == "TSception" else 2.5e-4, 128)
        finetune_losses, finetune_counts = train_epochs(
            model, target_clean[train_idx], target_labels[train_idx],
            device, seed + 1, 4, 1e-4, 64)
        logits = predict(model, target_clean[test_idx], device)
        fold_pred = logits.mean(axis=1).argmax(axis=1)
        if np.any(prediction[test_idx] != -1):
            raise RuntimeError("outer test overlap")
        prediction[test_idx] = fold_pred
        fold_row = {
            "fold": fold, "seed": seed,
            "target_train_idx": train_idx.tolist(), "target_test_idx": test_idx.tolist(),
            "target_test_video_ids": sorted(forbidden_videos),
            "pretraining_subjects": sorted(set(source_subjects)),
            "pretraining_subject_count": len(set(source_subjects)),
            "pretraining_trials": int(len(pretrained_labels)),
            "pretraining_video_overlap_with_test": sorted(forbidden_videos & set(source_video_ids)),
            "pretraining_class_counts": pretrain_counts,
            "finetune_class_counts": finetune_counts,
            "pretraining_losses": pretrain_losses,
            "finetune_losses": finetune_losses,
            "test_labels": target_labels[test_idx].tolist(),
            "test_predictions": fold_pred.tolist(),
            "test_accuracy": float(accuracy_score(target_labels[test_idx], fold_pred)),
        }
        folds.append(fold_row)
        print(f"[transfer] {args.family}/{args.subject}/fold{fold} "
              f"acc={fold_row['test_accuracy']:.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(prediction < 0):
        raise RuntimeError("incomplete outer test coverage")
    majority = np.full_like(target_labels, target_counts.argmax())
    summary = {
        "status": "complete",
        "amendment_id": "emotion_faced_v1_stimulus_disjoint_transfer_pilot_20260926",
        "stage": "FACED development pilot only",
        "subject": args.subject, "family": args.family,
        "endpoint": endpoint, "decoder": decoder,
        "class_counts": target_counts.tolist(),
        "macro_f1": float(f1_score(target_labels, prediction, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(target_labels, prediction)),
        "majority_macro_f1": float(f1_score(target_labels, majority, average="macro", zero_division=0)),
        "labels": target_labels.tolist(), "predictions": prediction.tolist(),
        "folds": folds,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[transfer] COMPLETE {args.family}/{args.subject} "
          f"macro_f1={summary['macro_f1']:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--development-allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", choices=PILOT, required=True)
    p.add_argument("--family", choices=tuple(FAMILIES), required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
