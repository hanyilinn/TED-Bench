#!/usr/bin/env python3
"""Matched joint-V/A versus single-head sham clean-waveform FACED pilot."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from run_emotion_faced_v1_decoder_pilot import digest, norm, seed_all, seed_from


PLAN_ID = "emotion_faced_v1_joint_va_pilot_20260927"
MASTER_SEED = 20260926
ARMS = ("joint", "V_only_sham", "A_only_sham")


def make_model4(source_root: Path, decoder: str) -> nn.Module:
    sys.dont_write_bytecode = True
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    if decoder == "TSception":
        from networks import TSception
        return TSception(num_classes=4, input_size=(1, 30, 512),
                         sampling_rate=128, num_T=15, num_S=15,
                         hidden=32, dropout_rate=0.5)
    if decoder == "DeepConvNet":
        from baselines import deepConvNet
        return deepConvNet(nChan=30, nTime=512, nClass=4, dropoutP=0.25)
    raise ValueError(f"unexpected decoder {decoder}")


def choose_folds(labels_v: np.ndarray, labels_a: np.ndarray, sid: str):
    subject_number = int(sid.split("-")[1])
    for offset in range(1000):
        seed = MASTER_SEED + subject_number + offset
        splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
        folds = list(splitter.split(np.zeros(28), labels_v))
        if all(
            all(np.unique(labels[idx]).size == 2 for labels in (labels_v, labels_a)
                for idx in (train_idx, test_idx))
            for train_idx, test_idx in folds
        ):
            return offset, seed, folds
    raise RuntimeError(f"no jointly class-covered four-fold split for {sid}")


@torch.no_grad()
def infer(model: nn.Module, trials: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    flat = norm(trials).reshape(-1, 1, 30, 512)
    outputs = []
    for start in range(0, len(flat), 128):
        batch = torch.from_numpy(flat[start:start + 128]).to(device)
        outputs.append(model(batch).detach().cpu().numpy())
    logits = np.concatenate(outputs).reshape(len(trials), 8, 4)
    if not np.isfinite(logits).all():
        raise RuntimeError("nonfinite held-out logits")
    return logits.mean(axis=1)


def run(args: argparse.Namespace) -> None:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    if (plan.get("plan_id") != PLAN_ID or plan.get("confirmation_access") is not False
            or plan.get("pilot_subjects") != ["sub-000", "sub-001", "sub-041"]
            or args.subject not in plan["pilot_subjects"]
            or args.subject not in allocation["development_subjects"]
            or args.subject in allocation["confirmation_subjects"]
            or args.subject in allocation["reserve_subjects"]
            or len(allocation["development_subjects"]) != 20):
        raise RuntimeError("pilot plan or allocation guard failed")
    if args.decoder not in plan["decoders"]:
        raise RuntimeError("decoder not in plan")
    cache_path = args.cache_root / f"{args.subject}.npz"
    manifest = json.loads((args.cache_root / f"{args.subject}.json").read_text(encoding="utf-8"))
    if (manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or manifest.get("status") != "complete"
            or manifest.get("edge_quality_gate_pass") is not True
            or manifest.get("cache_sha256") != digest(cache_path)):
        raise RuntimeError("corrected cache provenance/quality failed")
    with np.load(cache_path, allow_pickle=False) as cache:
        clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
        labels_v = np.asarray(cache["labels_V"], dtype=np.int64)
        labels_a = np.asarray(cache["labels_A"], dtype=np.int64)
    if (clean.shape != (28, 8, 30, 512)
            or labels_v.shape != (28,) or labels_a.shape != (28,)
            or min(np.bincount(labels_v, minlength=2)) < 4
            or min(np.bincount(labels_a, minlength=2)) < 4):
        raise RuntimeError("pilot signal/label geometry or eligibility failed")
    offset, fold_seed, folds = choose_folds(labels_v, labels_a, args.subject)
    train_idx, test_idx = folds[args.fold]
    init_seed = seed_from(MASTER_SEED, "FACED", "jointVA", args.decoder, args.subject, args.fold, "init")
    train_seed = seed_from(MASTER_SEED, "FACED", "jointVA", args.decoder, args.subject, args.fold, "train")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    seed_all(init_seed)
    initial = make_model4(args.source_root, args.decoder)
    initial_state = {key: value.detach().cpu().clone() for key, value in initial.state_dict().items()}
    if args.smoke:
        initial.eval()
        with torch.no_grad():
            output = initial(torch.zeros(2, 1, 30, 512))
        if output.shape != (2, 4) or not torch.isfinite(output).all():
            raise RuntimeError(f"four-logit model smoke failed: {tuple(output.shape)}")
        print(json.dumps({"smoke_pass": True, "subject": args.subject,
                          "decoder": args.decoder, "fold": args.fold,
                          "fold_seed_offset": offset, "test_count": len(test_idx),
                          "model_output_shape": list(output.shape)}))
        return

    out_dir = args.output_root / args.decoder / args.subject
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"fold{args.fold}.json"
    if target.exists():
        prior = json.loads(target.read_text(encoding="utf-8"))
        if (prior.get("status") == "complete" and prior.get("plan_id") == PLAN_ID
                and prior.get("cache_sha256") == manifest["cache_sha256"]
                and prior.get("fold_seed") == fold_seed):
            print(f"[jointVA] skip complete {args.decoder}/{args.subject}/fold{args.fold}", flush=True)
            return
        raise RuntimeError("existing output has mismatched provenance; refusing overwrite")

    train_x = norm(clean[train_idx]).reshape(-1, 8, 1, 30, 512)
    train_v = labels_v[train_idx]
    train_a = labels_a[train_idx]
    counts_v = np.bincount(train_v, minlength=2).astype(np.float32)
    counts_a = np.bincount(train_a, minlength=2).astype(np.float32)
    weights_v = len(train_v) / (2 * counts_v)
    weights_a = len(train_a) / (2 * counts_a)
    criterion_v = nn.CrossEntropyLoss(weight=torch.tensor(weights_v, device=device))
    criterion_a = nn.CrossEntropyLoss(weight=torch.tensor(weights_a, device=device))
    epochs = 32 if args.decoder == "TSception" else 24
    lr = 1e-3 if args.decoder == "TSception" else 5e-4
    arm_results = {}
    for arm in ARMS:
        seed_all(init_seed)
        model = make_model4(args.source_root, args.decoder).to(device)
        model.load_state_dict(initial_state, strict=True)
        if any(not torch.equal(model.state_dict()[key].cpu(), value)
               for key, value in initial_state.items()):
            raise RuntimeError("arm initialization mismatch")
        seed_all(train_seed)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_v),
                          torch.from_numpy(train_a)),
            batch_size=4, shuffle=True,
            generator=torch.Generator().manual_seed(train_seed),
            pin_memory=True, num_workers=0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        history = []
        for _ in range(epochs):
            model.train()
            numerator = 0.0
            denominator = 0
            for batch_x, batch_v, batch_a in loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_v = batch_v.to(device, non_blocking=True)
                batch_a = batch_a.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                output = model(batch_x.reshape(-1, 1, 30, 512))
                loss_v = criterion_v(output[:, :2], batch_v.repeat_interleave(8))
                loss_a = criterion_a(output[:, 2:], batch_a.repeat_interleave(8))
                loss = 0.5 * (loss_v + loss_a) if arm == "joint" else (
                    loss_v if arm == "V_only_sham" else loss_a)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"nonfinite {arm} training loss")
                loss.backward()
                optimizer.step()
                numerator += float(loss.detach().cpu()) * len(batch_v)
                denominator += len(batch_v)
            history.append(numerator / denominator)
        logits = infer(model, clean[test_idx], device)
        pred_v = logits[:, :2].argmax(axis=1).tolist()
        pred_a = logits[:, 2:].argmax(axis=1).tolist()
        checkpoint = {
            "plan_id": PLAN_ID, "arm": arm, "decoder": args.decoder,
            "subject": args.subject, "fold": args.fold,
            "cache_sha256": manifest["cache_sha256"],
            "fold_seed": fold_seed, "init_seed": init_seed, "train_seed": train_seed,
            "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist(),
            "epochs": epochs, "lr": lr, "weight_decay": 1e-4,
            "state_dict": {key: value.detach().cpu().clone()
                           for key, value in model.state_dict().items()},
        }
        checkpoint_path = out_dir / f"fold{args.fold}_{arm}.pt"
        temp_checkpoint = checkpoint_path.with_suffix(".tmp")
        torch.save(checkpoint, temp_checkpoint)
        temp_checkpoint.replace(checkpoint_path)
        arm_results[arm] = {
            "train_loss_by_epoch": history,
            "test_predictions_V": pred_v if arm != "A_only_sham" else None,
            "test_predictions_A": pred_a if arm != "V_only_sham" else None,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": digest(checkpoint_path),
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    result = {
        "status": "complete", "plan_id": PLAN_ID,
        "subject": args.subject, "decoder": args.decoder, "fold": args.fold,
        "cache_sha256": manifest["cache_sha256"],
        "fold_seed_offset": offset, "fold_seed": fold_seed,
        "init_seed": init_seed, "train_seed": train_seed,
        "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist(),
        "labels_V_test": labels_v[test_idx].tolist(),
        "labels_A_test": labels_a[test_idx].tolist(),
        "hyperparameters": {"epochs": epochs, "lr": lr,
                            "weight_decay": 1e-4, "batch_size_trials": 4,
                            "normalizer": "per-segment z", "supervision": "segment"},
        "arms": arm_results,
    }
    temp_json = target.with_suffix(".tmp")
    temp_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temp_json.replace(target)
    print(f"[jointVA] COMPLETE {args.decoder}/{args.subject}/fold{args.fold}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--decoder", choices=("TSception", "DeepConvNet"), required=True)
    parser.add_argument("--fold", type=int, choices=range(4), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run(arguments)
