#!/usr/bin/env python3
"""Frozen FACED corrected-cache 2-s segment-loss development screen."""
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

from run_emotion_faced_v1_decoder_pilot import FAMILIES, norm, seed_all, seed_from
from run_emotion_faced_v1_fixed_epoch_dev import FIXED_EPOCHS
from run_emotion_faced_v1_window_length_dev import make_window_model, views_from_corrected


AMENDMENT = "emotion_faced_v1_corrected_2s_segment_dev_20260927"
FAMILIES_TO_RUN = ("V_TS", "A_TS", "V_DC", "A_DC")
MASTER_SEED = 20260926
SECONDS = 2
N_VIEWS = 16
N_TIME = 256


@torch.no_grad()
def infer(model: nn.Module, views: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    flat = norm(views).reshape(-1, 1, 30, N_TIME)
    outputs = []
    for start in range(0, len(flat), 128):
        batch = torch.from_numpy(flat[start:start + 128]).to(device)
        outputs.append(model(batch).detach().cpu().numpy())
    logits = np.concatenate(outputs).reshape(len(views), N_VIEWS, 2)
    if not np.isfinite(logits).all():
        raise RuntimeError("nonfinite 2-second inference logits")
    return logits


def run(args: argparse.Namespace) -> None:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
    plan = json.loads(args.amendment.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if (plan.get("amendment_id") != AMENDMENT
            or plan.get("confirmation_access") is not False
            or len(subjects) != 20 or len(set(subjects)) != 20
            or args.subject not in subjects or args.family not in FAMILIES_TO_RUN):
        raise RuntimeError("frozen amendment or development allocation mismatch")
    manifest = json.loads((args.cache_root / f"{args.subject}.json").read_text(encoding="utf-8"))
    if (manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or manifest.get("status") != "complete"
            or manifest.get("edge_quality_gate_pass") is not True
            or manifest.get("window_mode") != "late32"
            or manifest.get("same_labels_ratings_video_order_and_source_samples") is not True):
        raise RuntimeError("corrected late32 cache provenance/quality gate failed")
    endpoint, decoder, _ = FAMILIES[args.family]
    with np.load(args.cache_root / f"{args.subject}.npz", allow_pickle=False) as data:
        segments = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(data[f"labels_{endpoint}"], dtype=np.int64)
    videos = np.asarray([int(row["video_index"]) for row in manifest["video_windows"]],
                        dtype=np.int64)
    if (segments.shape != (28, 8, 30, 512) or labels.shape != (28,)
            or not set(np.unique(labels)) <= {0, 1}
            or videos.shape != (28,) or set(videos.tolist()) != set(range(1, 29))
            or not np.isfinite(segments).all()):
        raise RuntimeError("invalid corrected-cache waveform/label/video geometry")
    views = views_from_corrected(segments, SECONDS)
    if views.shape != (28, N_VIEWS, 30, N_TIME):
        raise RuntimeError("invalid reconstructed 2-second view geometry")
    counts = np.bincount(labels, minlength=2)
    out_dir = args.output_root / args.family / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
        if (prior.get("amendment_id") != AMENDMENT
                or prior.get("family") != args.family
                or prior.get("subject") != args.subject
                or prior.get("cache_sha256") != manifest["cache_sha256"]):
            raise RuntimeError("existing 2-second output provenance mismatch")
        if prior.get("status") in {"complete", "ineligible"}:
            print(f"[2s] skip {args.family}/{args.subject}", flush=True)
            return
    base = {"amendment_id": AMENDMENT,
            "stage": "FACED corrected-cache 2-second development clean screen",
            "family": args.family, "subject": args.subject,
            "endpoint": endpoint, "decoder": decoder,
            "seconds": SECONDS, "n_views": N_VIEWS, "n_time": N_TIME,
            "class_counts": counts.tolist(), "cache_sha256": manifest["cache_sha256"],
            "confirmation_access": False}
    if counts.min() < 4:
        summary_path.write_text(json.dumps({**base, "status": "ineligible",
                                            "reason": "fewer than four video trials in one class"},
                                           indent=2) + "\n", encoding="utf-8")
        print(f"[2s] INELIGIBLE {args.family}/{args.subject}", flush=True)
        return
    if any(out_dir.glob("fold*.pt")):
        raise RuntimeError("partial 2-second checkpoints exist; audit before resuming")
    hp = {"epochs": FIXED_EPOCHS[args.family],
          "lr": 1e-3 if decoder == "TSception" else 5e-4,
          "weight_decay": 1e-4, "batch_size_trials": 4,
          "normalization": "z_segment", "supervision": "segment"}
    split = StratifiedKFold(n_splits=4, shuffle=True,
                            random_state=MASTER_SEED + int(args.subject.split("-")[1]))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    predictions = np.full(28, -1, dtype=np.int64)
    folds = []
    for fold, (train_idx, test_idx) in enumerate(split.split(np.zeros(28), labels)):
        if set(videos[train_idx]) & set(videos[test_idx]):
            raise RuntimeError("train/test video identity overlap")
        seed = seed_from(MASTER_SEED, "FACED", args.family, args.subject, fold)
        seed_all(seed)
        model = make_window_model(args.source_root, decoder, N_TIME).to(device)
        train_x = norm(views[train_idx]).reshape(-1, N_VIEWS, 1, 30, N_TIME)
        train_y = labels[train_idx]
        train_counts = np.bincount(train_y, minlength=2).astype(np.float32)
        weights = len(train_y) / (2 * np.maximum(train_counts, 1))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                      weight_decay=hp["weight_decay"])
        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
            batch_size=hp["batch_size_trials"], shuffle=True,
            generator=torch.Generator().manual_seed(seed), pin_memory=True,
            num_workers=0)
        epoch_losses = []
        for _ in range(hp["epochs"]):
            model.train()
            losses = []
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch_x.reshape(-1, 1, 30, N_TIME))
                loss = criterion(logits, batch_y.repeat_interleave(N_VIEWS))
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite 2-second training loss")
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            epoch_losses.append(float(np.mean(losses)))
        test_logits = infer(model, views[test_idx], device)
        fold_predictions = test_logits.mean(axis=1).argmax(axis=1)
        if np.any(predictions[test_idx] != -1):
            raise RuntimeError("outer-test video overlap")
        predictions[test_idx] = fold_predictions
        fold_record = {"fold": fold, "seed": seed,
                       "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist(),
                       "test_video_ids": videos[test_idx].tolist(),
                       "train_class_counts": train_counts.astype(int).tolist(),
                       "epoch_losses": epoch_losses,
                       "test_predictions": fold_predictions.tolist()}
        checkpoint = {"amendment_id": AMENDMENT, "family": args.family,
                      "subject": args.subject, "cache_sha256": manifest["cache_sha256"],
                      "hyperparameters": hp, "fold_record": fold_record,
                      "state_dict": {k: v.detach().cpu().clone()
                                     for k, v in model.state_dict().items()}}
        target = out_dir / f"fold{fold}.pt"
        temp = target.with_suffix(".tmp")
        torch.save(checkpoint, temp)
        temp.replace(target)
        folds.append(fold_record)
        print(f"[2s] {args.family}/{args.subject}/fold{fold} "
              f"accuracy={accuracy_score(labels[test_idx], fold_predictions):.4f}",
              flush=True)
        del model, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(predictions < 0):
        raise RuntimeError("incomplete outer-test predictions")
    result = {**base, "status": "complete", "hyperparameters": hp,
              "labels": labels.tolist(), "predictions": predictions.tolist(),
              "macro_f1": float(f1_score(labels, predictions,
                                         average="macro", zero_division=0)),
              "accuracy": float(accuracy_score(labels, predictions)),
              "folds": folds}
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[2s] COMPLETE {args.family}/{args.subject} "
          f"macro_f1={result['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--family", choices=FAMILIES_TO_RUN, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(args)
