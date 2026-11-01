#!/usr/bin/env python3
"""Development-only A/TSception seed-ensemble clean-anchor screen."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


MASTER_SEED = 20260926
SUBJECTS = (0, 14, 16, 30, 1, 5, 9, 13, 17, 21, 25, 29)
ORIGINAL_V2_SUBJECTS = {0, 14, 16, 30}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    spec.loader.exec_module(module)
    return module


def member_path(root: Path, member: int, subject: int, fold: int) -> Path:
    return root / "models" / f"member{member}" / f"sub{subject:02d}" / f"fold{fold}.pt"


def baseline_path(v2_root: Path, gate_root: Path, subject: int, fold: int) -> Path:
    if subject in ORIGINAL_V2_SUBJECTS:
        return (v2_root / "models" / "noise_augmented" / "shared" / "A" /
                "TSception" / f"sub{subject:02d}" / f"fold{fold}.pt")
    return gate_root / "models" / "A_TS" / f"sub{subject:02d}" / f"fold{fold}.pt"


def fold_splits(base, labels: np.ndarray, subject: int):
    skf = StratifiedKFold(n_splits=5, shuffle=True,
                          random_state=MASTER_SEED + subject)
    for fold, (trainval_idx, test_idx) in enumerate(skf.split(np.zeros(40), labels)):
        train_idx, val_idx = train_test_split(
            trainval_idx, test_size=0.2, stratify=labels[trainval_idx],
            random_state=base.stable_seed(MASTER_SEED, "A", subject, fold, "val"))
        yield fold, train_idx, val_idx, test_idx


def train_fold(base, source_root: Path, root: Path, member: int, subject: int,
               fold: int, train_idx: np.ndarray, val_idx: np.ndarray,
               test_idx: np.ndarray, clean: np.ndarray, variant: np.ndarray,
               labels: np.ndarray, device: torch.device):
    seed = base.stable_seed(MASTER_SEED, "v6", "A", "TSception", subject, fold,
                            "member", member)
    base.seed_all(seed)
    hp = base.hyperparameters("TSception")
    model = base.make_model(source_root, "TSception").to(device)
    train_x = base.window_global_z(variant[train_idx]).reshape(-1, 28, 512)
    train_y_trials = labels[train_idx]
    train_y = np.repeat(train_y_trials, 15)
    counts = np.bincount(train_y_trials, minlength=2).astype(np.float32)
    weights = len(train_y_trials) / (2.0 * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"],
                                   weight_decay=hp["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x[:, None]), torch.from_numpy(train_y)),
        batch_size=hp["batch_size"], shuffle=True, generator=generator,
        pin_memory=True, num_workers=0)

    best_score, best_epoch, best_state, stale = -1.0, 0, None, 0
    history = []
    for epoch in range(1, 121):
        model.train()
        losses = []
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        clean_f1 = base.evaluate_model(model, clean[val_idx], labels[val_idx], device)["macro_f1"]
        variant_f1 = base.evaluate_model(model, variant[val_idx], labels[val_idx], device)["macro_f1"]
        score = 0.5 * (clean_f1 + variant_f1)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "clean_val_macro_f1": clean_f1,
                        "variant_val_macro_f1": variant_f1,
                        "selection_score": score})
        if score > best_score + 1e-8:
            best_score, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch >= 20 and stale >= 15:
            break
    if best_state is None:
        raise RuntimeError("no checkpoint selected")
    payload = {
        "amendment_id": "emotion_deap_v6_a_ts_three_seed_clean_anchor_dev_20260926",
        "member": member, "subject": subject, "fold": fold, "seed": seed,
        "train_idx": train_idx.tolist(), "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(), "hyperparameters": hp,
        "best_epoch": best_epoch, "best_selection_score": best_score,
        "history": history, "state_dict": best_state,
    }
    path = member_path(root, member, subject, fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)
    del model
    torch.cuda.empty_cache()
    return {k: v for k, v in payload.items() if k not in {"history", "state_dict"}}


def evaluate_clean(base, source_root: Path, root: Path, v2_root: Path,
                   gate_root: Path, subject: int, clean: np.ndarray,
                   labels: np.ndarray, device: torch.device):
    truth, baseline_pred, ensemble_pred = [], [], []
    fold_rows = []
    for fold, _, _, expected_test in fold_splits(base, labels, subject):
        paths = [baseline_path(v2_root, gate_root, subject, fold)] + [
            member_path(root, member, subject, fold) for member in (1, 2)]
        logits = []
        for path in paths:
            saved = torch.load(path, map_location="cpu", weights_only=False)
            actual_test = np.asarray(saved["test_idx"], dtype=np.int64)
            if not np.array_equal(actual_test, expected_test):
                raise RuntimeError(f"fold mismatch {path}")
            model = base.make_model(source_root, "TSception").to(device)
            model.load_state_dict(saved["state_dict"])
            model.eval()
            logits.append(base.logits_for_trials(model, clean[expected_test], device))
            del model
        baseline_trial = logits[0].mean(axis=1).argmax(axis=1)
        ensemble_trial = np.mean(logits, axis=0).mean(axis=1).argmax(axis=1)
        truth.extend(labels[expected_test].tolist())
        baseline_pred.extend(baseline_trial.tolist())
        ensemble_pred.extend(ensemble_trial.tolist())
        fold_rows.append({"fold": fold, "test_idx": expected_test.tolist(),
                          "baseline_predictions": baseline_trial.tolist(),
                          "ensemble_predictions": ensemble_trial.tolist()})
        torch.cuda.empty_cache()
    baseline_f1 = float(f1_score(truth, baseline_pred, average="macro", zero_division=0))
    ensemble_f1 = float(f1_score(truth, ensemble_pred, average="macro", zero_division=0))
    return {"subject": subject, "status": "complete", "n_trials": len(truth),
            "baseline_clean_macro_f1": baseline_f1,
            "ensemble_clean_macro_f1": ensemble_f1,
            "paired_clean_gain": ensemble_f1 - baseline_f1,
            "folds": fold_rows}


def run_subject(args, base, mix, subject: int, device: torch.device):
    clean, variant, assignment = mix.make_variant_data(
        base, args.source_root, args.experiment_root, subject, 0.5)
    _, labels = base.load_subject(args.source_root, "A", subject)
    rows = []
    for fold, train_idx, val_idx, test_idx in fold_splits(base, labels, subject):
        for member in (1, 2):
            path = member_path(args.experiment_root, member, subject, fold)
            if path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=False)
                if not np.array_equal(np.asarray(saved["test_idx"]), test_idx):
                    raise RuntimeError(f"existing checkpoint fold mismatch: {path}")
                row = {k: v for k, v in saved.items() if k not in {"history", "state_dict"}}
                print(f"[train] reused sub{subject:02d} fold{fold} member{member}", flush=True)
            else:
                row = train_fold(base, args.source_root, args.experiment_root,
                                 member, subject, fold, train_idx, val_idx,
                                 test_idx, clean, variant, labels, device)
                print(f"[train] sub{subject:02d} fold{fold} member{member} "
                      f"epoch={row['best_epoch']} score={row['best_selection_score']:.4f}",
                      flush=True)
            rows.append(row)
        base.atomic_json(args.experiment_root / "train_manifests" /
                         f"sub{subject:02d}.json",
                         {"status": "running", "subject": subject, "folds": rows})
    base.atomic_json(args.experiment_root / "train_manifests" /
                     f"sub{subject:02d}.json",
                     {"status": "complete", "subject": subject, "folds": rows,
                      "augmentation_assignment": {str(k): [v[0], float(v[1])]
                                                  for k, v in sorted(assignment.items())}})
    result = evaluate_clean(base, args.source_root, args.experiment_root,
                            args.v2_root, args.gate_root, subject,
                            clean, labels, device)
    base.atomic_json(args.experiment_root / "eval_clean" / f"sub{subject:02d}.json", result)
    print(f"[eval] sub{subject:02d} baseline={result['baseline_clean_macro_f1']:.4f} "
          f"ensemble={result['ensemble_clean_macro_f1']:.4f} "
          f"gain={result['paired_clean_gain']:+.4f}", flush=True)


def analyze(args, base):
    rows = [json.loads((args.experiment_root / "eval_clean" /
                        f"sub{subject:02d}.json").read_text(encoding="utf-8"))
            for subject in SUBJECTS]
    if any(row["status"] != "complete" or row["n_trials"] != 40 for row in rows):
        raise RuntimeError("incomplete development subject")
    baseline = float(np.mean([row["baseline_clean_macro_f1"] for row in rows]))
    ensemble = float(np.mean([row["ensemble_clean_macro_f1"] for row in rows]))
    gain = float(np.mean([row["paired_clean_gain"] for row in rows]))
    positive = sum(row["paired_clean_gain"] > 0 for row in rows)
    advance = bool(ensemble >= 0.57 and gain >= 0.015 and positive >= 8)
    result = {
        "amendment_id": "emotion_deap_v6_a_ts_three_seed_clean_anchor_dev_20260926",
        "development_only": True, "subjects": list(SUBJECTS),
        "mean_baseline_clean_macro_f1": baseline,
        "mean_ensemble_clean_macro_f1": ensemble,
        "mean_paired_clean_gain": gain, "positive_gain_subjects": positive,
        "n_subjects": len(rows), "advance_to_denoiser_grid": advance,
        "subject_rows": {str(row["subject"]): {
            "baseline_clean_macro_f1": row["baseline_clean_macro_f1"],
            "ensemble_clean_macro_f1": row["ensemble_clean_macro_f1"],
            "paired_clean_gain": row["paired_clean_gain"]} for row in rows},
        "interpretation": "exploratory screen; not independent confirmation"
    }
    output = args.experiment_root / "analysis_dev"
    output.mkdir(parents=True, exist_ok=True)
    base.atomic_json(output / "summary.json", result)
    lines = ["# DEAP v6 A×TSception three-seed clean-anchor screen", "",
             "Exploratory development data only; independent unit is subject.", "",
             f"Original clean macro-F1: {baseline:.4f}",
             f"Three-seed clean macro-F1: {ensemble:.4f}",
             f"Mean paired gain: {gain:+.4f}; positive subjects: {positive}/12", "",
             f"Prelocked advance rule: {'PASS' if advance else 'FAIL'}", "",
             "No v6 result is an independent DEAP confirmation."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("run", "analyze"), required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--experiment-root", type=Path, required=True)
    p.add_argument("--v2-root", type=Path, required=True)
    p.add_argument("--gate-root", type=Path, required=True)
    p.add_argument("--base-code", type=Path, required=True)
    p.add_argument("--mix-code", type=Path, required=True)
    p.add_argument("--subjects", type=int, nargs="+", default=list(SUBJECTS))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    base = load_module("deap_v1_base", args.base_code)
    mix = load_module("deap_mix_base", args.mix_code)
    if args.stage == "analyze":
        analyze(args, base)
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        for subject in args.subjects:
            if subject not in SUBJECTS:
                raise ValueError(f"subject {subject} is outside v6 development set")
            run_subject(args, base, mix, subject, device)


if __name__ == "__main__":
    main()
