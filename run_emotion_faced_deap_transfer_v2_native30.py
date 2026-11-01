#!/usr/bin/env python3
"""Native-30 FACED transfer pilot with DEAP midline interpolation."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import run_emotion_faced_deap_transfer_v1 as prior


AMENDMENT = "emotion_faced_deap_transfer_v2_native30_pilot_20260927"
FAMILIES = prior.FAMILIES
PILOT = prior.PILOT
SOURCE_SUBJECTS = prior.SOURCE_SUBJECTS
FACED_CHANNELS = prior.FACED_CHANNELS
MIDLINE = {"Fz": ("F3", "F4"), "Cz": ("C3", "C4"),
           "Pz": ("P3", "P4"), "Oz": ("O1", "O2")}


def validate(args):
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    if (plan.get("amendment_id") != AMENDMENT
            or len(set(allocation["development_subjects"])) != 20
            or not set(PILOT) <= set(allocation["development_subjects"])):
        raise RuntimeError("v2 plan or FACED allocation mismatch")
    return prior.sha256(args.plan)


def reref30(data):
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 4 or data.shape[-2:] != (30, 512):
        raise RuntimeError(f"wrong native30 geometry {data.shape}")
    out = data - data.mean(axis=-2, keepdims=True)
    if not np.isfinite(out).all():
        raise RuntimeError("nonfinite native30 EEG")
    return out.astype(np.float32)


def source_to_native30(clean, deap_channels):
    deap_channels = tuple(deap_channels)
    if (len(deap_channels) != 28 or set(deap_channels) - set(FACED_CHANNELS)
            != {"AF3", "AF4"} or set(FACED_CHANNELS) - set(deap_channels)
            != set(MIDLINE)):
        raise RuntimeError("unexpected DEAP/FACED scalp map")
    pieces = []
    for name in FACED_CHANNELS:
        if name in deap_channels:
            pieces.append(clean[:, :, deap_channels.index(name), :])
        else:
            a, b = MIDLINE[name]
            pieces.append(.5 * (clean[:, :, deap_channels.index(a), :]
                                  + clean[:, :, deap_channels.index(b), :]))
    out = np.stack(pieces, axis=2)
    if out.shape[-2:] != (30, 512):
        raise RuntimeError("source interpolation failed")
    return reref30(out)


def load_source(base, source_root, endpoint):
    xs, ys = [], []
    for subject in SOURCE_SUBJECTS:
        raw, label = base.load_subject(source_root, endpoint, subject)
        xs.append(source_to_native30(base.clean_filter(raw), base.CHANNELS))
        ys.append(label)
    x, y = np.concatenate(xs), np.concatenate(ys)
    if x.shape != (480, 15, 30, 512) or y.shape != (480,):
        raise RuntimeError("source batch shape mismatch")
    return x, y


def load_target(cache_root, sid, endpoint):
    cache_path = cache_root / f"{sid}.npz"
    meta = json.loads((cache_root / f"{sid}.json").read_text(encoding="utf-8"))
    if (meta.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or meta.get("status") != "complete"
            or meta.get("edge_quality_gate_pass") is not True
            or meta.get("window_mode") != "late32"
            or meta.get("same_labels_ratings_video_order_and_source_samples") is not True):
        raise RuntimeError(f"uncorrected FACED cache {sid}")
    with np.load(cache_path, allow_pickle=False) as data:
        x = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        y = np.asarray(data[f"labels_{endpoint}"], dtype=np.int64)
        channels = tuple(str(ch) for ch in data["channels"])
    videos = [int(row["video_index"]) for row in meta["video_windows"]]
    if (x.shape != (28, 8, 30, 512) or y.shape != (28,)
            or channels != FACED_CHANNELS or set(videos) != set(range(1, 29))
            or len(videos) != 28 or prior.sha256(cache_path) != meta["cache_sha256"]):
        raise RuntimeError(f"FACED target provenance mismatch {sid}")
    return reref30(x), y, meta["cache_sha256"]


def make_model(source_root, decoder):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source_root))
    if decoder == "TSception":
        from networks import TSception
        return TSception(num_classes=2, input_size=(1, 30, 512),
                         sampling_rate=128, num_T=15, num_S=15,
                         hidden=32, dropout_rate=.5)
    from baselines import deepConvNet
    return deepConvNet(nChan=30, nTime=512, nClass=2, dropoutP=.25)


def train_epochs(model, trials, labels, device, seed, epochs, lr, batch_size):
    if len(trials) != len(labels):
        raise RuntimeError("label/trial count mismatch")
    x = prior.norm(trials).reshape(-1, 1, 30, 512)
    y = np.repeat(labels, trials.shape[1])
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = len(labels) / (2.0 * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                        batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed),
                        pin_memory=True, num_workers=0)
    losses = []
    for _ in range(epochs):
        model.train()
        one = []
        for bx, by in loader:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            one.append(float(loss.item()))
        losses.append(float(np.mean(one)))
    return losses, counts.astype(int).tolist()


@torch.no_grad()
def predict(model, trials, device):
    model.eval()
    x = prior.norm(trials).reshape(-1, 1, 30, 512)
    outs = []
    for start in range(0, len(x), 128):
        outs.append(model(torch.from_numpy(x[start:start + 128]).to(device))
                    .detach().cpu().numpy())
    logits = np.concatenate(outs).reshape(len(trials), trials.shape[1], 2)
    return logits.mean(axis=1).argmax(axis=1)


def smoke(args, plan_sha, base, device):
    raw, _ = base.load_subject(args.source_root, "V", SOURCE_SUBJECTS[0])
    source = source_to_native30(base.clean_filter(raw)[:1], base.CHANNELS)
    target, _, target_sha = load_target(args.cache_root, PILOT[0], "V")
    results = {}
    for decoder in ("TSception", "DeepConvNet"):
        model = make_model(args.source_root, decoder).to(device).eval()
        with torch.no_grad():
            source_out = model(torch.from_numpy(prior.norm(source[:1, :1])
                                                .reshape(1, 1, 30, 512)).to(device))
            target_out = model(torch.from_numpy(prior.norm(target[:1, :1])
                                                .reshape(1, 1, 30, 512)).to(device))
        if source_out.shape != target_out.shape or source_out.shape != (1, 2):
            raise RuntimeError(f"{decoder} native30 smoke mismatch")
        results[decoder] = list(source_out.shape)
    out = {"amendment_id": AMENDMENT, "plan_sha256": plan_sha,
           "status": "smoke_complete_no_model_outcomes",
           "source_shape": list(source.shape), "target_shape": list(target.shape),
           "source_midline": MIDLINE, "target_cache_sha256": target_sha,
           "model_output_shapes": results}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "smoke.json").write_text(json.dumps(out, indent=2) + "\n",
                                                 encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


def pretrain(args, plan_sha, base, family, device):
    endpoint, decoder = FAMILIES[family]
    path = args.output_root / "pretrain" / f"{family}.pt"
    if path.exists():
        old = torch.load(path, map_location="cpu", weights_only=False)
        if old.get("amendment_id") != AMENDMENT or old.get("plan_sha256") != plan_sha:
            raise RuntimeError("existing native30 checkpoint mismatch")
        print(f"[pretrain] skip {family}", flush=True)
        return
    x, y = load_source(base, args.source_root, endpoint)
    seed = prior.stable_seed(prior.MASTER_SEED, AMENDMENT, "source", family)
    prior.seed_all(seed)
    model = make_model(args.source_root, decoder).to(device)
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    losses, counts = train_epochs(model, x, y, device, seed, 12,
                                  5e-4 if decoder == "TSception" else 2.5e-4, 128)
    result = {"amendment_id": AMENDMENT, "plan_sha256": plan_sha,
              "family": family, "source_subjects": list(SOURCE_SUBJECTS),
              "source_trials": len(y), "source_class_counts": counts,
              "target_channels": list(FACED_CHANNELS), "source_midline": MIDLINE,
              "seed": seed, "pretrain_losses": losses,
              "initial_state_dict": initial,
              "pretrained_state_dict": {k: v.detach().cpu().clone()
                                        for k, v in model.state_dict().items()}}
    prior.save_torch(path, result)
    print(f"[pretrain] COMPLETE {family} loss={losses[-1]:.5f}", flush=True)


def pilot(args, plan_sha, family, sid, device):
    if sid not in PILOT:
        raise RuntimeError("target outside native30 pilot")
    endpoint, decoder = FAMILIES[family]
    source_cp = args.output_root / "pretrain" / f"{family}.pt"
    cp = torch.load(source_cp, map_location="cpu", weights_only=False)
    if (cp.get("amendment_id") != AMENDMENT or cp.get("plan_sha256") != plan_sha
            or cp.get("family") != family or cp.get("target_channels")
            != list(FACED_CHANNELS)):
        raise RuntimeError("source checkpoint mismatch")
    x, y, target_sha = load_target(args.cache_root, sid, endpoint)
    if np.bincount(y, minlength=2).min() < 4:
        raise RuntimeError("target pilot subject ineligible")
    path = args.output_root / "pilot" / family / sid / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if (old.get("amendment_id") != AMENDMENT or old.get("plan_sha256") != plan_sha
                or old.get("target_cache_sha256") != target_sha):
            raise RuntimeError("existing pilot provenance mismatch")
        if old.get("status") == "complete":
            print(f"[pilot] skip {family}/{sid}", flush=True)
            return
    split = StratifiedKFold(n_splits=4, shuffle=True,
                            random_state=prior.MASTER_SEED + int(sid.split("-")[1]))
    pred_transfer = np.full(28, -1, dtype=np.int64)
    pred_scratch = np.full(28, -1, dtype=np.int64)
    folds = []
    for fold, (train_idx, test_idx) in enumerate(split.split(np.zeros(28), y)):
        seed = prior.stable_seed(prior.MASTER_SEED, AMENDMENT, "target",
                                 family, sid, fold)
        transfer = make_model(args.source_root, decoder).to(device)
        transfer.load_state_dict(cp["pretrained_state_dict"])
        prior.seed_all(seed)
        trans_losses, trans_counts = train_epochs(
            transfer, x[train_idx], y[train_idx], device, seed, 4, 1e-4, 64)
        fold_transfer = predict(transfer, x[test_idx], device)
        scratch = make_model(args.source_root, decoder).to(device)
        scratch.load_state_dict(cp["initial_state_dict"])
        prior.seed_all(seed)
        scratch_losses, scratch_counts = train_epochs(
            scratch, x[train_idx], y[train_idx], device, seed, 4, 1e-4, 64)
        fold_scratch = predict(scratch, x[test_idx], device)
        if (trans_counts != scratch_counts or np.any(pred_transfer[test_idx] >= 0)
                or np.any(pred_scratch[test_idx] >= 0)):
            raise RuntimeError("target split/control mismatch")
        pred_transfer[test_idx] = fold_transfer
        pred_scratch[test_idx] = fold_scratch
        folds.append({"fold": fold, "target_train_idx": train_idx.tolist(),
                      "target_test_idx": test_idx.tolist(),
                      "test_labels": y[test_idx].tolist(),
                      "transfer_test_predictions": fold_transfer.tolist(),
                      "scratch_test_predictions": fold_scratch.tolist(),
                      "transfer_losses": trans_losses,
                      "scratch_losses": scratch_losses,
                      "train_class_counts": trans_counts, "seed": seed})
        del transfer, scratch
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(pred_transfer < 0) or np.any(pred_scratch < 0):
        raise RuntimeError("incomplete held-out video coverage")
    result = {"status": "complete", "amendment_id": AMENDMENT,
              "plan_sha256": plan_sha, "family": family, "subject": sid,
              "target_cache_sha256": target_sha,
              "source_checkpoint_sha256": prior.sha256(source_cp),
              "target_channels": list(FACED_CHANNELS), "labels": y.tolist(),
              "transfer_predictions": pred_transfer.tolist(),
              "scratch_predictions": pred_scratch.tolist(),
              "transfer_macro_f1": float(f1_score(y, pred_transfer,
                                                  average="macro", zero_division=0)),
              "scratch_macro_f1": float(f1_score(y, pred_scratch,
                                                 average="macro", zero_division=0)),
              "folds": folds, "confirmation_access": False}
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[pilot] COMPLETE {family}/{sid} "
          f"transfer={result['transfer_macro_f1']:.4f} "
          f"scratch={result['scratch_macro_f1']:.4f}", flush=True)


def analyze(args, plan_sha):
    families = {}
    for family in FAMILIES:
        rows = []
        for sid in PILOT:
            row = json.loads((args.output_root / "pilot" / family / sid / "summary.json")
                             .read_text(encoding="utf-8"))
            if (row.get("status") != "complete" or row.get("plan_sha256") != plan_sha
                    or row.get("family") != family or row.get("subject") != sid):
                raise RuntimeError("pilot result provenance mismatch")
            rows.append(row)
        transfer = np.asarray([r["transfer_macro_f1"] for r in rows])
        scratch = np.asarray([r["scratch_macro_f1"] for r in rows])
        delta = transfer - scratch
        positive = int(np.sum(delta > 1e-12))
        family_pass = bool(transfer.mean() >= .55 and delta.mean() >= .03
                           and positive >= 2)
        families[family] = {"mean_transfer_macro_f1": float(transfer.mean()),
                            "mean_scratch_macro_f1": float(scratch.mean()),
                            "mean_paired_delta": float(delta.mean()),
                            "positive_subjects": positive,
                            "pilot_progression_pass": family_pass,
                            "subject_rows": [{"subject": r["subject"],
                                              "transfer": r["transfer_macro_f1"],
                                              "scratch": r["scratch_macro_f1"]}
                                             for r in rows]}
    passed = sum(v["pilot_progression_pass"] for v in families.values())
    result = {"amendment_id": AMENDMENT, "plan_sha256": plan_sha,
              "pilot_subjects": list(PILOT), "families": families,
              "passed_families": passed, "advance_to_full_development": passed >= 3,
              "independent_confirmation": False}
    out = args.output_root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n",
                                      encoding="utf-8")
    lines = ["# DEAP→FACED native-30 transfer pilot", "",
             "Three previously examined FACED development participants; participant-level paired macro-F1 on four video-disjoint folds.",
             "Source DEAP midline channels were interpolated; FACED target used all 30 measured scalp channels.",
             "The target-only scratch arm used the same target input, initial state, folds and training schedule.", "",
             "| Family | Transfer | Scratch | Paired Δ | Improved subjects | Pilot progression |",
             "|---|---:|---:|---:|---:|:---:|"]
    for family, row in families.items():
        lines.append(f"| {family} | {row['mean_transfer_macro_f1']:.4f} | "
                     f"{row['mean_scratch_macro_f1']:.4f} | "
                     f"{row['mean_paired_delta']:+.4f} | "
                     f"{row['positive_subjects']}/3 | "
                     f"{'PASS' if row['pilot_progression_pass'] else 'FAIL'} |")
    lines += ["", f"Advance to all 20 development participants: "
              f"{'YES' if result['advance_to_full_development'] else 'NO'}.",
              "No artifact/SNR/denoiser or confirmation claim follows from this clean pilot.",
              "The original 26-channel pilot remains a failed separate experiment.", "",
              "Procedure reference: Kassis et al., *Scientific Agent Skills*, arXiv:2609.00065 (current v2 checked 2026-09-27); used to fix participant-level paired design and progression, not to validate outcomes.", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("smoke", "pretrain", "pilot", "analyze"),
                   required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--base-code", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--family", choices=tuple(FAMILIES))
    p.add_argument("--subject", choices=PILOT)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    plan_sha = validate(args)
    if args.stage == "analyze":
        analyze(args, plan_sha)
        return
    base = prior.load_module("deap_faced_native30_base", args.base_code)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.stage == "smoke":
        smoke(args, plan_sha, base, device)
    elif args.stage == "pretrain":
        if args.family is None:
            raise RuntimeError("family required")
        pretrain(args, plan_sha, base, args.family, device)
    else:
        if args.family is None or args.subject is None:
            raise RuntimeError("family and subject required")
        pilot(args, plan_sha, args.family, args.subject, device)


if __name__ == "__main__":
    main()
