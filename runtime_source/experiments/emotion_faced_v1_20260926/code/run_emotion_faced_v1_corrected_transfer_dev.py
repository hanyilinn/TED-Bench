#!/usr/bin/env python3
"""Corrected-cache FACED development transfer with stimulus-disjoint pretraining."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from run_emotion_faced_v1_decoder_pilot import FAMILIES, make_model, predict, seed_all, seed_from
from run_emotion_faced_v1_stimulus_disjoint_transfer import train_epochs


AMENDMENT = "emotion_faced_v1_corrected_transfer_full_dev_20260927"
MASTER_SEED = 20260926
FAMILIES_TO_RUN = ("V_TS", "A_TS", "V_DC", "A_DC")


def load_subject(cache_root: Path, sid: str, endpoint: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    manifest = json.loads((cache_root / f"{sid}.json").read_text(encoding="utf-8"))
    if (manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or manifest.get("status") != "complete"
            or manifest.get("edge_quality_gate_pass") is not True
            or manifest.get("window_mode") != "late32"
            or manifest.get("same_labels_ratings_video_order_and_source_samples") is not True):
        raise RuntimeError(f"incorrect FACED corrected-cache provenance: {sid}")
    with np.load(cache_root / f"{sid}.npz", allow_pickle=False) as data:
        clean = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(data[f"labels_{endpoint}"], dtype=np.int64)
    videos = np.asarray([int(row["video_index"]) for row in manifest["video_windows"]],
                        dtype=np.int64)
    if (clean.shape != (28, 8, 30, 512) or labels.shape != (28,)
            or not set(np.unique(labels)) <= {0, 1}
            or videos.shape != (28,) or set(videos.tolist()) != set(range(1, 29))
            or not np.isfinite(clean).all()):
        raise RuntimeError(f"corrected-cache geometry or labels invalid: {sid}")
    return clean, labels, videos, manifest["cache_sha256"]


def run(args: argparse.Namespace) -> None:
    plan = json.loads(args.amendment.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    development = sorted(allocation["development_subjects"])
    if (plan.get("amendment_id") != AMENDMENT
            or plan.get("confirmation_access") is not False
            or len(development) != 20 or len(set(development)) != 20
            or args.subject not in development or args.family not in FAMILIES_TO_RUN):
        raise RuntimeError("plan, family, or development allocation mismatch")
    endpoint, decoder, _ = FAMILIES[args.family]
    target_clean, target_labels, target_videos, target_sha = load_subject(
        args.cache_root, args.subject, endpoint)
    target_counts = np.bincount(target_labels, minlength=2)
    out_dir = args.output_root / args.family / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
        if (prior.get("amendment_id") != AMENDMENT
                or prior.get("subject") != args.subject
                or prior.get("family") != args.family
                or prior.get("target_cache_sha256") != target_sha):
            raise RuntimeError("existing transfer result has mismatched provenance")
        if prior.get("status") in {"complete", "ineligible"}:
            print(f"[corrected-transfer] skip {args.family}/{args.subject}", flush=True)
            return
    if min(target_counts) < 4:
        summary_path.write_text(json.dumps({
            "status": "ineligible", "amendment_id": AMENDMENT,
            "subject": args.subject, "family": args.family,
            "class_counts": target_counts.tolist(),
            "target_cache_sha256": target_sha,
            "reason": "fewer than four target videos in a class",
            "confirmation_access": False,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"[corrected-transfer] INELIGIBLE {args.family}/{args.subject}", flush=True)
        return
    if any(out_dir.glob("fold*.pt")):
        raise RuntimeError("partial transfer checkpoints exist without a complete summary; audit manually")
    other = {sid: load_subject(args.cache_root, sid, endpoint)
             for sid in development if sid != args.subject}
    if len(other) != 19:
        raise RuntimeError("expected 19 source development participants")
    source_hash_digest = hashlib.sha256("\n".join(
        f"{sid}\t{other[sid][3]}" for sid in sorted(other)).encode()).hexdigest()
    split = StratifiedKFold(n_splits=4, shuffle=True,
                            random_state=MASTER_SEED + int(args.subject.split("-")[1]))
    transfer_predictions = np.full(28, -1, dtype=np.int64)
    scratch_predictions = np.full(28, -1, dtype=np.int64)
    folds = []
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for fold, (train_idx, test_idx) in enumerate(split.split(np.zeros(28), target_labels)):
        forbidden = set(target_videos[test_idx].tolist())
        source_trials, source_labels, source_videos = [], [], []
        for sid, (trials, labels, videos, _) in other.items():
            allowed = np.asarray([i for i, video in enumerate(videos)
                                  if int(video) not in forbidden], dtype=np.int64)
            if len(allowed) != 28 - len(forbidden):
                raise RuntimeError(f"source video exclusion mismatch: {sid}")
            source_trials.append(trials[allowed])
            source_labels.append(labels[allowed])
            source_videos.extend(videos[allowed].tolist())
        if forbidden & set(source_videos):
            raise RuntimeError("held-out video identity in source pretraining")
        pretrain_x = np.concatenate(source_trials)
        pretrain_y = np.concatenate(source_labels)
        seed = seed_from(MASTER_SEED, "FACED", "corrected_transfer", args.family,
                         args.subject, fold)
        seed_all(seed)
        transfer_model = make_model(args.source_root, decoder).to(device)
        pretrain_losses, pretrain_counts = train_epochs(
            transfer_model, pretrain_x, pretrain_y, device, seed, 12,
            5e-4 if decoder == "TSception" else 2.5e-4, 128)
        seed_all(seed + 1)
        transfer_losses, target_train_counts = train_epochs(
            transfer_model, target_clean[train_idx], target_labels[train_idx],
            device, seed + 1, 4, 1e-4, 64)
        transfer_logits = predict(transfer_model, target_clean[test_idx], device)
        transfer_fold = transfer_logits.mean(axis=1).argmax(axis=1)

        seed_all(seed)
        scratch_model = make_model(args.source_root, decoder).to(device)
        seed_all(seed + 1)
        scratch_losses, scratch_counts = train_epochs(
            scratch_model, target_clean[train_idx], target_labels[train_idx],
            device, seed + 1, 4, 1e-4, 64)
        if scratch_counts != target_train_counts:
            raise RuntimeError("matched control uses different target label counts")
        scratch_logits = predict(scratch_model, target_clean[test_idx], device)
        scratch_fold = scratch_logits.mean(axis=1).argmax(axis=1)
        if (np.any(transfer_predictions[test_idx] != -1)
                or np.any(scratch_predictions[test_idx] != -1)):
            raise RuntimeError("outer test-video overlap")
        transfer_predictions[test_idx] = transfer_fold
        scratch_predictions[test_idx] = scratch_fold
        fold_record = {
            "fold": fold, "seed": seed,
            "target_train_idx": train_idx.tolist(),
            "target_test_idx": test_idx.tolist(),
            "target_test_video_ids": sorted(forbidden),
            "pretraining_subject_count": len(other),
            "pretraining_trials": int(len(pretrain_y)),
            "pretraining_video_overlap_with_test": [],
            "pretraining_class_counts": pretrain_counts,
            "target_train_class_counts": target_train_counts,
            "pretraining_losses": pretrain_losses,
            "transfer_finetune_losses": transfer_losses,
            "scratch_train_losses": scratch_losses,
            "target_test_labels": target_labels[test_idx].tolist(),
            "transfer_test_predictions": transfer_fold.tolist(),
            "scratch_test_predictions": scratch_fold.tolist(),
        }
        checkpoint = {
            "amendment_id": AMENDMENT, "family": args.family,
            "subject": args.subject, "target_cache_sha256": target_sha,
            "source_cache_hash_digest": source_hash_digest,
            "fold_record": fold_record,
            "transfer_state_dict": {k: v.detach().cpu().clone()
                                    for k, v in transfer_model.state_dict().items()},
            "scratch_state_dict": {k: v.detach().cpu().clone()
                                   for k, v in scratch_model.state_dict().items()},
        }
        target = out_dir / f"fold{fold}.pt"
        temp = target.with_suffix(".tmp")
        torch.save(checkpoint, temp)
        temp.replace(target)
        folds.append(fold_record)
        print(f"[corrected-transfer] {args.family}/{args.subject}/fold{fold} "
              f"transfer={accuracy_score(target_labels[test_idx], transfer_fold):.4f} "
              f"scratch={accuracy_score(target_labels[test_idx], scratch_fold):.4f}",
              flush=True)
        del transfer_model, scratch_model, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(transfer_predictions < 0) or np.any(scratch_predictions < 0):
        raise RuntimeError("missing out-of-fold video prediction")
    summary = {
        "status": "complete", "amendment_id": AMENDMENT,
        "stage": "FACED corrected clean-carrier full development, not confirmation",
        "subject": args.subject, "family": args.family,
        "endpoint": endpoint, "decoder": decoder,
        "target_cache_sha256": target_sha,
        "source_cache_hash_digest": source_hash_digest,
        "class_counts": target_counts.tolist(),
        "labels": target_labels.tolist(),
        "transfer_predictions": transfer_predictions.tolist(),
        "scratch_predictions": scratch_predictions.tolist(),
        "transfer_macro_f1": float(f1_score(target_labels, transfer_predictions,
                                            average="macro", zero_division=0)),
        "scratch_macro_f1": float(f1_score(target_labels, scratch_predictions,
                                           average="macro", zero_division=0)),
        "transfer_accuracy": float(accuracy_score(target_labels, transfer_predictions)),
        "scratch_accuracy": float(accuracy_score(target_labels, scratch_predictions)),
        "folds": folds, "confirmation_access": False,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[corrected-transfer] COMPLETE {args.family}/{args.subject} "
          f"transfer_macro_f1={summary['transfer_macro_f1']:.4f} "
          f"scratch_macro_f1={summary['scratch_macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--amendment", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--family", choices=FAMILIES_TO_RUN, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(args)
