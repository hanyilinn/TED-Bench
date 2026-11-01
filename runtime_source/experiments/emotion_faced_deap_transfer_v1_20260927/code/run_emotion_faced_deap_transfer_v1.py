#!/usr/bin/env python3
"""DEAP-to-FACED clean-waveform transfer pilot on frozen development subjects."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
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


AMENDMENT = "emotion_faced_deap_transfer_v1_pilot_20260927"
SOURCE_SUBJECTS = (0, 1, 5, 9, 13, 14, 16, 17, 21, 25, 29, 30)
PILOT = ("sub-000", "sub-001", "sub-041")
FAMILIES = {"V_TS": ("V", "TSception"), "A_TS": ("A", "TSception"),
            "V_DC": ("V", "DeepConvNet"), "A_DC": ("A", "DeepConvNet")}
FACED_CHANNELS = ("Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2",
                  "FC5", "FC6", "Cz", "C3", "C4", "T7", "T8", "CP1", "CP2",
                  "CP5", "CP6", "Pz", "P3", "P4", "P7", "P8", "PO3",
                  "PO4", "Oz", "O1", "O2")
MASTER_SEED = 20260926


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_seed(*parts) -> int:
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def seed_all(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def validate_plan(args):
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    if (plan.get("amendment_id") != AMENDMENT
            or plan["source_dataset"]["subjects_zero_indexed"] != list(SOURCE_SUBJECTS)
            or plan["target_dataset"]["pilot_subjects"] != list(PILOT)
            or plan["families"] != list(FAMILIES)
            or plan["target_dataset"]["confirmation_access"] is not False
            or len(set(allocation["development_subjects"])) != 20
            or not set(PILOT) <= set(allocation["development_subjects"])):
        raise RuntimeError("plan or frozen FACED development allocation mismatch")
    return plan, sha256(args.plan)


def common_channel_indices(deap_channels):
    common = tuple(ch for ch in deap_channels if ch in FACED_CHANNELS)
    if (len(common) != 26 or set(deap_channels) - set(common) != {"AF3", "AF4"}
            or set(FACED_CHANNELS) - set(common) != {"Fz", "Cz", "Pz", "Oz"}):
        raise RuntimeError("unexpected 26-channel intersection")
    return common, [deap_channels.index(ch) for ch in common], [FACED_CHANNELS.index(ch)
                                                                for ch in common]


def reref_26(trials: np.ndarray) -> np.ndarray:
    if trials.ndim != 4 or trials.shape[-2:] != (26, 512):
        raise RuntimeError(f"invalid 26-channel segment geometry {trials.shape}")
    out = trials.astype(np.float32) - trials.mean(axis=-2, keepdims=True).astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("nonfinite rereferenced EEG")
    return out


def norm(trials: np.ndarray) -> np.ndarray:
    mean = trials.mean(axis=(-2, -1), keepdims=True)
    sd = trials.std(axis=(-2, -1), keepdims=True)
    out = (trials - mean) / np.maximum(sd, 1e-6)
    if not np.isfinite(out).all():
        raise RuntimeError("nonfinite normalized EEG")
    return out.astype(np.float32)


def make_model(source_root: Path, decoder: str):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source_root))
    if decoder == "TSception":
        from networks import TSception
        return TSception(num_classes=2, input_size=(1, 26, 512),
                         sampling_rate=128, num_T=15, num_S=15,
                         hidden=32, dropout_rate=.5)
    from baselines import deepConvNet
    return deepConvNet(nChan=26, nTime=512, nClass=2, dropoutP=.25)


def train_epochs(model, trials, labels, device, seed, epochs, lr, batch_size):
    if len(trials) != len(labels):
        raise RuntimeError("trial-label mismatch")
    segment_count = trials.shape[1]
    x = norm(trials).reshape(-1, 1, 26, 512)
    y = np.repeat(labels, segment_count)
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
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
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
    x = norm(trials).reshape(-1, 1, 26, 512)
    outs = []
    for start in range(0, len(x), 128):
        outs.append(model(torch.from_numpy(x[start:start + 128]).to(device))
                    .detach().cpu().numpy())
    logits = np.concatenate(outs).reshape(len(trials), trials.shape[1], 2)
    return logits.mean(axis=1).argmax(axis=1)


def load_source_trials(base, source_root, endpoint):
    common, source_idx, _ = common_channel_indices(tuple(base.CHANNELS))
    trials, labels = [], []
    for sid in SOURCE_SUBJECTS:
        raw, y = base.load_subject(source_root, endpoint, sid)
        clean = base.clean_filter(raw)
        trials.append(reref_26(clean[:, :, source_idx, :]))
        labels.append(y)
    x = np.concatenate(trials)
    y = np.concatenate(labels)
    if x.shape != (480, 15, 26, 512) or y.shape != (480,):
        raise RuntimeError("unexpected source-trial geometry")
    return x, y, common


def load_target(cache_root, sid, endpoint, common):
    manifest_path = cache_root / f"{sid}.json"
    cache_path = cache_root / f"{sid}.npz"
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (meta.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or meta.get("status") != "complete"
            or meta.get("edge_quality_gate_pass") is not True
            or meta.get("window_mode") != "late32"
            or meta.get("same_labels_ratings_video_order_and_source_samples") is not True):
        raise RuntimeError(f"uncorrected FACED cache: {sid}")
    with np.load(cache_path, allow_pickle=False) as data:
        x = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        y = np.asarray(data[f"labels_{endpoint}"], dtype=np.int64)
        channels = tuple(str(ch) for ch in data["channels"])
    if (x.shape != (28, 8, 30, 512) or y.shape != (28,)
            or channels != FACED_CHANNELS or sha256(cache_path) != meta["cache_sha256"]):
        raise RuntimeError(f"FACED cache mismatch: {sid}")
    videos = [int(row["video_index"]) for row in meta["video_windows"]]
    if len(videos) != 28 or set(videos) != set(range(1, 29)):
        raise RuntimeError(f"unexpected FACED video identities: {sid}")
    idx = [channels.index(ch) for ch in common]
    return reref_26(x[:, :, idx, :]), y, sha256(cache_path)


def save_torch(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def smoke(args, plan_sha, base, device):
    common, source_idx, _ = common_channel_indices(tuple(base.CHANNELS))
    raw, _ = base.load_subject(args.source_root, "V", SOURCE_SUBJECTS[0])
    source = reref_26(base.clean_filter(raw)[:1, :, source_idx, :])
    target, _, target_sha = load_target(args.cache_root, PILOT[0], "V", common)
    shapes = {}
    for decoder in ("TSception", "DeepConvNet"):
        model = make_model(args.source_root, decoder).to(device).eval()
        with torch.no_grad():
            sx = torch.from_numpy(norm(source[:1, :1]).reshape(1, 1, 26, 512)).to(device)
            tx = torch.from_numpy(norm(target[:1, :1]).reshape(1, 1, 26, 512)).to(device)
            source_out = model(sx).detach().cpu().numpy()
            target_out = model(tx).detach().cpu().numpy()
        if (source_out.shape != (1, 2) or target_out.shape != (1, 2)
                or not np.isfinite(source_out).all() or not np.isfinite(target_out).all()):
            raise RuntimeError(f"model smoke failed: {decoder}")
        shapes[decoder] = [list(source_out.shape), list(target_out.shape)]
    result = {"amendment_id": AMENDMENT, "plan_sha256": plan_sha,
              "status": "smoke_complete_no_model_outcomes", "common_channels": list(common),
              "source_shape": list(source.shape), "target_shape": list(target.shape),
              "target_cache_sha256": target_sha, "model_output_shapes": shapes}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "smoke.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def pretrain(args, plan_sha, base, family, device):
    endpoint, decoder = FAMILIES[family]
    output = args.output_root / "pretrain" / f"{family}.pt"
    if output.exists():
        old = torch.load(output, map_location="cpu", weights_only=False)
        if old.get("amendment_id") != AMENDMENT or old.get("plan_sha256") != plan_sha:
            raise RuntimeError("existing pretraining checkpoint provenance mismatch")
        print(f"[pretrain] skip {family}", flush=True)
        return
    source_x, source_y, common = load_source_trials(base, args.source_root, endpoint)
    seed = stable_seed(MASTER_SEED, AMENDMENT, "source", family)
    seed_all(seed)
    model = make_model(args.source_root, decoder).to(device)
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    losses, counts = train_epochs(
        model, source_x, source_y, device, seed, 12,
        5e-4 if decoder == "TSception" else 2.5e-4, 128)
    result = {"amendment_id": AMENDMENT, "plan_sha256": plan_sha,
              "family": family, "endpoint": endpoint, "decoder": decoder,
              "source_subjects": list(SOURCE_SUBJECTS), "source_trials": len(source_y),
              "source_class_counts": counts, "common_channels": list(common),
              "seed": seed, "pretrain_losses": losses,
              "initial_state_dict": initial,
              "pretrained_state_dict": {k: v.detach().cpu().clone()
                                        for k, v in model.state_dict().items()}}
    save_torch(output, result)
    print(f"[pretrain] COMPLETE {family} source_trials={len(source_y)} "
          f"loss={losses[-1]:.5f}", flush=True)


def pilot(args, plan_sha, base, family, sid, device):
    if sid not in PILOT:
        raise RuntimeError("target outside fixed pilot")
    endpoint, decoder = FAMILIES[family]
    source_cp = args.output_root / "pretrain" / f"{family}.pt"
    checkpoint = torch.load(source_cp, map_location="cpu", weights_only=False)
    if (checkpoint.get("amendment_id") != AMENDMENT
            or checkpoint.get("plan_sha256") != plan_sha
            or checkpoint.get("family") != family):
        raise RuntimeError("pretraining checkpoint provenance mismatch")
    common, _, _ = common_channel_indices(tuple(base.CHANNELS))
    if checkpoint["common_channels"] != list(common):
        raise RuntimeError("pretraining/target montage mismatch")
    trials, labels, target_sha = load_target(args.cache_root, sid, endpoint, common)
    if np.bincount(labels, minlength=2).min() < 4:
        raise RuntimeError(f"pilot subject ineligible for fourfold: {sid}/{family}")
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
                            random_state=MASTER_SEED + int(sid.split("-")[1]))
    transfer_pred = np.full(28, -1, dtype=np.int64)
    scratch_pred = np.full(28, -1, dtype=np.int64)
    folds = []
    for fold, (train_idx, test_idx) in enumerate(split.split(np.zeros(28), labels)):
        seed = stable_seed(MASTER_SEED, AMENDMENT, "target", family, sid, fold)
        transfer = make_model(args.source_root, decoder).to(device)
        transfer.load_state_dict(checkpoint["pretrained_state_dict"])
        seed_all(seed)
        transfer_losses, train_counts = train_epochs(
            transfer, trials[train_idx], labels[train_idx], device,
            seed, 4, 1e-4, 64)
        transfer_fold = predict(transfer, trials[test_idx], device)
        scratch = make_model(args.source_root, decoder).to(device)
        scratch.load_state_dict(checkpoint["initial_state_dict"])
        seed_all(seed)
        scratch_losses, scratch_counts = train_epochs(
            scratch, trials[train_idx], labels[train_idx], device,
            seed, 4, 1e-4, 64)
        scratch_fold = predict(scratch, trials[test_idx], device)
        if (train_counts != scratch_counts or np.any(transfer_pred[test_idx] >= 0)
                or np.any(scratch_pred[test_idx] >= 0)):
            raise RuntimeError("control imbalance or test overlap")
        transfer_pred[test_idx] = transfer_fold
        scratch_pred[test_idx] = scratch_fold
        folds.append({"fold": fold, "target_train_idx": train_idx.tolist(),
                      "target_test_idx": test_idx.tolist(),
                      "test_labels": labels[test_idx].tolist(),
                      "transfer_test_predictions": transfer_fold.tolist(),
                      "scratch_test_predictions": scratch_fold.tolist(),
                      "transfer_losses": transfer_losses,
                      "scratch_losses": scratch_losses,
                      "train_class_counts": train_counts,
                      "seed": seed})
        del transfer, scratch
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if np.any(transfer_pred < 0) or np.any(scratch_pred < 0):
        raise RuntimeError("missing held-out-video predictions")
    result = {"status": "complete", "amendment_id": AMENDMENT,
              "plan_sha256": plan_sha, "family": family, "subject": sid,
              "target_cache_sha256": target_sha, "source_checkpoint_sha256": sha256(source_cp),
              "common_channels": list(common), "labels": labels.tolist(),
              "transfer_predictions": transfer_pred.tolist(),
              "scratch_predictions": scratch_pred.tolist(),
              "transfer_macro_f1": float(f1_score(labels, transfer_pred,
                                                  average="macro", zero_division=0)),
              "scratch_macro_f1": float(f1_score(labels, scratch_pred,
                                                 average="macro", zero_division=0)),
              "folds": folds, "confirmation_access": False}
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[pilot] COMPLETE {family}/{sid} "
          f"transfer={result['transfer_macro_f1']:.4f} "
          f"scratch={result['scratch_macro_f1']:.4f}", flush=True)


def analyze(args, plan_sha):
    rows = {}
    for family in FAMILIES:
        family_rows = []
        for sid in PILOT:
            path = args.output_root / "pilot" / family / sid / "summary.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            if (row.get("status") != "complete" or row.get("plan_sha256") != plan_sha
                    or row.get("family") != family or row.get("subject") != sid):
                raise RuntimeError("pilot summary incomplete or mismatched")
            family_rows.append(row)
        transfer = np.asarray([r["transfer_macro_f1"] for r in family_rows])
        scratch = np.asarray([r["scratch_macro_f1"] for r in family_rows])
        delta = transfer - scratch
        passed = bool(transfer.mean() >= .55 and delta.mean() >= .03
                      and np.sum(delta > 1e-12) >= 2)
        rows[family] = {"mean_transfer_macro_f1": float(transfer.mean()),
                        "mean_scratch_macro_f1": float(scratch.mean()),
                        "mean_paired_delta": float(delta.mean()),
                        "positive_subjects": int(np.sum(delta > 1e-12)),
                        "pilot_progression_pass": passed,
                        "subject_rows": [{"subject": r["subject"],
                                          "transfer": r["transfer_macro_f1"],
                                          "scratch": r["scratch_macro_f1"]}
                                         for r in family_rows]}
    passed_count = sum(row["pilot_progression_pass"] for row in rows.values())
    payload = {"amendment_id": AMENDMENT, "plan_sha256": plan_sha,
               "pilot_subjects": list(PILOT), "families": rows,
               "passed_families": passed_count,
               "advance_to_full_development": passed_count >= 3,
               "independent_confirmation": False}
    out = args.output_root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(payload, indent=2) + "\n",
                                      encoding="utf-8")
    lines = ["# DEAP→FACED 26-channel transfer pilot", "",
             "Three previously examined FACED development subjects; four held-out-video folds each.",
             "The target-only scratch arm uses the identical target input, folds, initial model state and training schedule.",
             "Scores are participant-level macro-F1; this is not independent confirmation.", "",
             "| Family | Transfer | Scratch | Paired Δ | Improved subjects | Pilot progression |",
             "|---|---:|---:|---:|---:|:---:|"]
    for family, row in rows.items():
        lines.append(f"| {family} | {row['mean_transfer_macro_f1']:.4f} | "
                     f"{row['mean_scratch_macro_f1']:.4f} | "
                     f"{row['mean_paired_delta']:+.4f} | "
                     f"{row['positive_subjects']}/3 | "
                     f"{'PASS' if row['pilot_progression_pass'] else 'FAIL'} |")
    lines += ["", f"Advance to all 20 FACED development subjects: "
              f"{'YES' if payload['advance_to_full_development'] else 'NO'}.",
              "FACED confirmation and reserve recordings remain unopened.", "",
              "Design procedure: Kassis et al., *Scientific Agent Skills*, "
              "arXiv:2609.00065 (current v2 checked 2026-09-27); "
              "used for paired participant-level design and fixed progression, not outcome validation.", ""]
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
    _, plan_sha = validate_plan(args)
    if args.stage == "analyze":
        analyze(args, plan_sha)
        return
    if args.stage == "smoke":
        base = load_module("deap_faced_transfer_base", args.base_code)
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        smoke(args, plan_sha, base, device)
        return
    if args.family is None or (args.stage == "pilot" and args.subject is None):
        raise RuntimeError("family and pilot subject required")
    base = load_module("deap_faced_transfer_base", args.base_code)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.stage == "pretrain":
        pretrain(args, plan_sha, base, args.family, device)
    else:
        pilot(args, plan_sha, base, args.family, args.subject, device)


if __name__ == "__main__":
    main()
