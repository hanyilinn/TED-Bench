#!/usr/bin/env python3
"""EEGNet under the IFNet paper's Table-I protocol (RTA + 1000 ep +
retrain + 10-model ensemble, 0.5-3.5 s window) — diagnostic reproduction.
protocol (Table I of Wang, Yao & Wang, IEEE TNSRE 2023).

Per subject:
  - 5-fold block-wise CV over the session-1 (T) trials
  - each fold trained twice (REPEAT=2) with different RNG states
  - training: full 4 s trials @256 Hz, batch 32, RTA (m=5) composed of
    RandomCrop(768) + CutMix + RandomErasing, AdamW(lr=2**-12, wd=0.01),
    1000 epochs, best checkpoint = deepcopy at first val_loss < 0.99*best
  - retrain: train+val merged, 500 epochs, optimizer state restored from the
    best checkpoint, stop when val_loss <= last train_loss
  - evaluation: single 0.5-3.5 s window (768 points @256 Hz) over the
    session-2 (E) trials; subject accuracy = mean over the 10 models

This is the paper protocol reproduction, NOT the benchmark protocol; it is
used to explain the gap between the paper's Table I and the benchmark's
unified-protocol numbers.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from classifiers.external.eegnet_ref import EEGNetRef
from classifiers.external.ifnet import _filter_bank
from run_clean_cross_session import _prepare_cache as _prepare_cs_cache
from protocols.experiment_v3 import _reset_seed
from utils.prepared_cache_v4 import atomic_json_dump

SFREQ = 256
TOTAL_POINTS = 1024
WINDOW_POINTS = 768  # 3 s cue window as in the paper
WIN_START = 128      # 0.5 s after cue
K_FOLD = 5
REPEAT = 2
EPOCHS = 1000
RETRAIN_EPOCHS = 500
RTA_M = 5
BATCH_SIZE = 32
BASE_LR = 2.0 ** -12
WEIGHT_DECAY = 0.01
SEED = 618


class RandomCrop:
    def __init__(self, points=WINDOW_POINTS):
        self.points = points

    def __call__(self, x: torch.Tensor, *args):
        N, C, T = x.shape
        s = random.randint(0, T - self.points)
        return x[..., s:s + self.points]


class CutMix:
    def __init__(self, probability=0.5, min_area=0.02, max_area=1 / 3):
        self.probability = probability
        self.min_area = min_area
        self.max_area = max_area

    def __call__(self, input: torch.Tensor, labels: torch.Tensor):
        _, _, width = input.size()
        for c in torch.unique(labels).tolist():
            idxes = torch.where(labels.cpu() == c)[0].tolist()
            for i in range(len(idxes) - 1):
                if random.random() > self.probability:
                    area = random.uniform(self.min_area, self.max_area) * width
                    w = int(area)
                    left = random.randint(0, width - w)
                    input[idxes[i], ..., left:left + w] = \
                        input[idxes[i + 1], ..., left:left + w]
        return input


class RandomErasing:
    def __init__(self, probability=0.5, min_area=0.02, max_area=1 / 3):
        self.probability = probability
        self.min_area = min_area
        self.max_area = max_area

    def __call__(self, x: torch.Tensor, *args):
        N, C, T = x.shape
        for i in range(N):
            if random.random() > self.probability:
                area = random.uniform(self.min_area, self.max_area) * T
                w = int(area)
                left = random.randint(0, T - w)
                x[i, ..., left:left + w] = 0.0
        return x


class RepeatedTrialAugmentation:
    def __init__(self, transforms, m=RTA_M):
        self.transforms = transforms
        self.m = m

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        if self.m == 1:
            return x, y
        data = torch.cat([self.transforms(x.clone(), y)
                          for _ in range(self.m)], dim=0)
        labels = torch.cat([y] * self.m, dim=0)
        return data, labels


def _window_split(x: np.ndarray, y: np.ndarray):
    """Single 0.5-3.5 s window per trial."""
    return x[..., WIN_START:WIN_START + WINDOW_POINTS], y


def _validate(model, data, labels, device):
    model.eval()
    losses, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for start in range(0, len(data), BATCH_SIZE * 4):
            x = torch.from_numpy(data[start:start + BATCH_SIZE * 4]).to(device)
            y = torch.from_numpy(labels[start:start + BATCH_SIZE * 4]).long().to(device)
            logits = model(x.unsqueeze(1))
            loss = nn.functional.cross_entropy(logits, y)
            losses += loss.item() * len(y)
            correct += int((logits.argmax(1) == y).sum())
            total += len(y)
    model.train()
    return losses / total, correct / total


def train_stage(model, optimizer, train_x, train_y, val_x, val_y, device,
                epochs, rta, stage):
    criterion = nn.CrossEntropyLoss()
    train_data = torch.from_numpy(train_x)
    train_labels = torch.from_numpy(train_y).long()
    loader = DataLoader(TensorDataset(train_data, train_labels),
                        batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    best_val_loss = float("inf")
    best_model, best_optimizer = None, None
    last_train_loss = float("inf")
    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            if rta:
                batch_x, batch_y = rta(batch_x, batch_y)
            optimizer.zero_grad()
            loss = criterion(model(batch_x.unsqueeze(1)), batch_y)
            loss.backward()
            optimizer.step()
            last_train_loss = loss.item()
        val_loss, val_acc = _validate(
            model, val_x[..., WIN_START:WIN_START + WINDOW_POINTS],
            val_y, device,
        )
        if stage == "train":
            if val_loss < best_val_loss * 0.99:
                best_val_loss = val_loss
                best_model = copy.deepcopy(model)
                best_optimizer = copy.deepcopy(optimizer.state_dict())
        else:  # retrain stop rule from the paper
            if val_loss <= last_train_loss:
                break
        if (epoch + 1) % 200 == 0:
            print(f"    [{stage}] epoch {epoch+1}/{epochs} "
                  f"loss={last_train_loss:.4f} val_loss={val_loss:.4f} "
                  f"val_acc={val_acc:.4f}", flush=True)
    if stage == "train":
        return best_model if best_model is not None else model, \
            best_optimizer, best_val_loss, last_train_loss
    return model, None, val_loss, last_train_loss


def run_subject(args, subject: str, device: str) -> dict:
    arrays, _ = _prepare_cs_cache(
        args.task, subject, args.cache_dir, args.verify_cache_hashes,
    )
    X1 = np.asarray(arrays["session1_clean"]).astype(np.float64)
    y1 = np.asarray(arrays["session1_labels"])
    X2 = np.asarray(arrays["session2_clean"]).astype(np.float64)
    y2 = np.asarray(arrays["session2_labels"])
    # EEGNet paper input: raw single-band channels (no filter bank)
    X1f = X1.astype(np.float32)
    X2f = X2.astype(np.float32)
    X2w, y2w = _window_split(X2f, y2)

    n = len(y1)
    rta_transform = lambda x, y: RandomErasing()(CutMix()(
        RandomCrop()(x), y), y)
    rta = RepeatedTrialAugmentation(rta_transform, m=RTA_M) \
        if not args.no_rta else None
    if args.fast:
        from sklearn.model_selection import train_test_split
        _reset_seed(618)
        fit_idx, val_idx = train_test_split(
            np.arange(n), test_size=0.2, stratify=y1, random_state=42)
        train_x, train_y = X1f[fit_idx], y1[fit_idx]
        val_x, val_y = X1f[val_idx], y1[val_idx]
        _reset_seed(618)
        nchan = X1f.shape[1]
        ncls = len(np.unique(y1))
        model = EEGNetRef(nChan=nchan, nTime=WINDOW_POINTS, nClass=ncls,
                          dropoutP=0.5, F1=8, D=2, C1=64).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR,
                                      weight_decay=WEIGHT_DECAY)
        model, optimizer_state, _, _ = train_stage(
            model, optimizer, train_x, train_y, val_x, val_y, device,
            600, rta, "train")
        test_loss, test_acc = _validate(model, X2w, y2w, device)
        print(f"fast subject={subject} test={test_acc:.4f}", flush=True)
        result = {
            "subject": subject, "status": "complete",
            "mean_test_acc": float(test_acc),
            "test_accs": [float(test_acc)],
            "protocol": "fast_single_model_600ep_rta",
        }
        args.save_dir.mkdir(parents=True, exist_ok=True)
        atomic_json_dump(result,
                         args.save_dir / f"subject_{subject}_fast.json")
        return result
    block = n // K_FOLD

    test_accs, val_accs = [], []
    for fold in range(min(K_FOLD, args.max_folds)):
        test_idx = np.arange(fold * block,
                             min((fold + 1) * block, n))
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        train_x, train_y = X1f[train_idx], y1[train_idx]
        val_x, val_y = X1f[test_idx], y1[test_idx]
        for repeat in range(min(REPEAT, args.max_repeats)):
            _reset_seed(SEED + fold * 100 + repeat)
            nchan = X1f.shape[1]
            ncls = len(np.unique(y1))
            model = EEGNetRef(
                nChan=nchan, nTime=WINDOW_POINTS, nClass=ncls,
                dropoutP=0.5, F1=8, D=2, C1=64,
            ).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY,
            )
            model, optimizer_state, best_val_loss, last_train_loss = \
                train_stage(model, optimizer, train_x, train_y, val_x, val_y,
                            device, EPOCHS, rta, "train")
            # retrain on train+val
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY,
            )
            optimizer.load_state_dict(optimizer_state)
            trainval_x = np.concatenate([train_x, val_x], axis=0)
            trainval_y = np.concatenate([train_y, val_y], axis=0)
            model, _, _, _ = train_stage(
                model, optimizer, trainval_x, trainval_y,
                val_x, val_y, device, RETRAIN_EPOCHS, rta, "retrain",
            )
            val_loss, val_acc = _validate(
                model, val_x[..., WIN_START:WIN_START + WINDOW_POINTS],
                val_y, device,
            )
            test_loss, test_acc = _validate(model, X2w, y2w, device)
            val_accs.append(val_acc)
            test_accs.append(test_acc)
            print(f"  fold {fold} repeat {repeat}: val={val_acc:.4f} "
                  f"test={test_acc:.4f}", flush=True)
    mean_test = float(np.mean(test_accs))
    mean_val = float(np.mean(val_accs))
    print(f"subject {subject}: mean test acc = {mean_test:.4f} "
          f"(models={len(test_accs)})", flush=True)
    return {
        "subject": subject,
        "mean_test_acc": mean_test,
        "mean_val_acc": mean_val,
        "test_accs": test_accs,
        "val_accs": val_accs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("mi_bci", "openbmi_mi"),
                        default="mi_bci")
    parser.add_argument("--subject", required=True)
    parser.add_argument("--fast", action="store_true",
                        help="single 80/20 model, 600 epochs, no retrain")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--max-folds", type=int, default=K_FOLD)
    parser.add_argument("--max-repeats", type=int, default=REPEAT)
    parser.add_argument("--no-rta", action="store_true",
                        help="disable repeated trial augmentation (ablation)")
    parser.add_argument(
        "--cache-dir", type=Path,
        default=Path("prepared_cache_clean_cross_session_v1"),
    )
    parser.add_argument("--save-dir", type=Path,
                        default=Path("results_eegnet_paper_cs"))
    parser.set_defaults(verify_cache_hashes=True)
    parser.add_argument("--skip-cache-hash-verification",
                        dest="verify_cache_hashes", action="store_false")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    device = f"cuda:{args.gpu}"
    result = run_subject(args, args.subject, device)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    result["status"] = "complete"
    result["completed_at"] = datetime.now().isoformat()
    atomic_json_dump(result,
                     args.save_dir / f"subject_{args.subject}.json")


if __name__ == "__main__":
    main()
