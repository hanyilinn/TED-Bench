#!/usr/bin/env python3
"""Pool FACED preallocated development subjects' four-fold clean predictions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


PILOT = {"sub-000", "sub-001", "sub-041", "sub-100"}
FAMILIES = {"V_TS": ("V", "TSception"), "A_TS": ("A", "TSception"),
            "V_DC": ("V", "DeepConvNet"), "A_DC": ("A", "DeepConvNet")}


def make_model(root: Path, decoder: str):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    if decoder == "TSception":
        from networks import TSception
        return TSception(num_classes=2, input_size=(1, 30, 512),
                         sampling_rate=128, num_T=15, num_S=15, hidden=32,
                         dropout_rate=0.5)
    from baselines import deepConvNet
    return deepConvNet(nChan=30, nTime=512, nClass=2, dropoutP=0.25)


@torch.no_grad()
def predict(model, trials: np.ndarray, device: torch.device):
    model.eval()
    mean = trials.mean(axis=(-2, -1), keepdims=True)
    std = trials.std(axis=(-2, -1), keepdims=True)
    flat = ((trials - mean) / np.maximum(std, 1e-6)).astype(np.float32).reshape(-1, 1, 30, 512)
    logits = []
    for start in range(0, len(flat), 128):
        logits.append(model(torch.from_numpy(flat[start:start+128]).to(device)).cpu().numpy())
    return np.concatenate(logits).reshape(len(trials), 8, 2).mean(axis=1).argmax(axis=1)


def ci95(values, seed: int):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    draws = rng.choice(values, size=(20000, len(values)), replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(draws, [0.025, 0.975])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--pilot-model-root", type=Path, required=True)
    p.add_argument("--development-model-root", type=Path, required=True)
    p.add_argument("--development-allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20 or not PILOT <= set(subjects):
        raise RuntimeError("unexpected FACED development allocation")
    payload = {"stage": "development only", "independent_unit": "subject",
               "subjects": subjects, "families": {}}
    for family, (endpoint, decoder) in FAMILIES.items():
        rows, excluded = {}, {}
        for sid in subjects:
            with np.load(args.cache_root / f"{sid}.npz", allow_pickle=False) as data:
                clean = np.asarray(data["clean_segments_uv"], dtype=np.float32)
                labels = np.asarray(data[f"labels_{endpoint}"], dtype=np.int64)
            counts = np.bincount(labels, minlength=2)
            if counts.min() < 4:
                excluded[sid] = {"reason": "fewer than four trials in a class",
                                 "class_counts": counts.tolist()}
                continue
            model_root = args.pilot_model_root if sid in PILOT else args.development_model_root
            pred = np.full(28, -1, dtype=np.int64)
            epochs = []
            for fold in range(4):
                path = model_root / family / sid / f"fold{fold}.pt"
                saved = torch.load(path, map_location="cpu", weights_only=False)
                idx = np.asarray(saved["test_idx"], dtype=np.int64)
                if len(idx) != 7 or np.any(pred[idx] != -1):
                    raise RuntimeError(f"invalid outer folds: {sid} {family}")
                model = make_model(args.source_root, decoder).to(device)
                model.load_state_dict(saved["state_dict"])
                pred[idx] = predict(model, clean[idx], device)
                epochs.append(int(saved["best_epoch"]))
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if np.any(pred == -1):
                raise RuntimeError(f"incomplete outer fold coverage: {sid} {family}")
            majority = int(counts.argmax())
            rows[sid] = {
                "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
                "accuracy": float(accuracy_score(labels, pred)),
                "majority_macro_f1": float(f1_score(labels, np.full_like(labels, majority),
                                                    average="macro", zero_division=0)),
                "class_counts": counts.tolist(), "pred_counts": np.bincount(pred, minlength=2).tolist(),
                "best_epochs": epochs, "labels": labels.tolist(), "predictions": pred.tolist(),
            }
        scores = [row["macro_f1"] for row in rows.values()]
        payload["families"][family] = {
            "endpoint": endpoint, "decoder": decoder,
            "mean_clean_macro_f1": float(np.mean(scores)),
            "clean_ci95_descriptive": ci95(scores, 20260926 + len(rows) + len(family)),
            "mean_majority_macro_f1": float(np.mean([row["majority_macro_f1"] for row in rows.values()])),
            "n_eligible_subjects": len(rows), "n_excluded_subjects": len(excluded),
            "excluded": excluded, "subject_rows": rows,
        }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = ["# FACED within-subject clean baseline, preallocated development subjects", "",
             "Four-fold pooled trial-level macro-F1. Subject is the independent unit; this is exploratory development, not confirmation.", "",
             "| Family | Eligible | Clean macro-F1 [95% descriptive CI] | Majority baseline |", "|---|---:|---:|---:|"]
    for family, row in payload["families"].items():
        ci = row["clean_ci95_descriptive"]
        lines.append(f"| {family} | {row['n_eligible_subjects']}/20 | "
                     f"{row['mean_clean_macro_f1']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | "
                     f"{row['mean_majority_macro_f1']:.4f} |")
    lines.append("")
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
