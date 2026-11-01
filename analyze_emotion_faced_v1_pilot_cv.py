#!/usr/bin/env python3
"""Pool out-of-fold clean predictions across FACED development pilot trials."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


SUBJECTS = ("sub-000", "sub-001", "sub-041")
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
def trial_predict(model, data: np.ndarray, device: torch.device):
    model.eval()
    mean = data.mean(axis=(-2, -1), keepdims=True)
    std = data.std(axis=(-2, -1), keepdims=True)
    flat = ((data - mean) / np.maximum(std, 1e-6)).astype(np.float32).reshape(-1, 1, 30, 512)
    logits = []
    for start in range(0, len(flat), 128):
        logits.append(model(torch.from_numpy(flat[start:start + 128]).to(device)).cpu().numpy())
    return np.concatenate(logits).reshape(len(data), 8, 2).mean(axis=1).argmax(axis=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    summary = {"stage": "FACED development pilot, 3 eligible subjects only",
               "independent_unit": "subject", "subjects": list(SUBJECTS), "families": {}}
    for family, (endpoint, decoder) in FAMILIES.items():
        rows = {}
        for sid in SUBJECTS:
            with np.load(args.cache_root / f"{sid}.npz", allow_pickle=False) as data:
                clean = np.asarray(data["clean_segments_uv"], dtype=np.float32)
                labels = np.asarray(data[f"labels_{endpoint}"], dtype=np.int64)
            pred = np.full(28, -1, dtype=np.int64)
            epochs = []
            for fold in range(4):
                path = args.model_root / family / sid / f"fold{fold}.pt"
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                test_idx = np.asarray(checkpoint["test_idx"], dtype=np.int64)
                if np.any(pred[test_idx] != -1):
                    raise RuntimeError(f"overlapping outer-test trials: {sid} {family}")
                model = make_model(args.source_root, decoder).to(device)
                model.load_state_dict(checkpoint["state_dict"])
                pred[test_idx] = trial_predict(model, clean[test_idx], device)
                epochs.append(int(checkpoint["best_epoch"]))
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if np.any(pred == -1):
                raise RuntimeError(f"incomplete outer-test coverage: {sid} {family}")
            majority = int(np.bincount(labels, minlength=2).argmax())
            rows[sid] = {
                "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
                "accuracy": float(accuracy_score(labels, pred)),
                "majority_macro_f1": float(f1_score(labels, np.full_like(labels, majority),
                                                    average="macro", zero_division=0)),
                "class_counts": np.bincount(labels, minlength=2).tolist(),
                "pred_counts": np.bincount(pred, minlength=2).tolist(),
                "best_epochs": epochs,
                "labels": labels.tolist(), "predictions": pred.tolist(),
            }
        summary["families"][family] = {
            "endpoint": endpoint, "decoder": decoder,
            "mean_clean_macro_f1": float(np.mean([r["macro_f1"] for r in rows.values()])),
            "mean_majority_macro_f1": float(np.mean([r["majority_macro_f1"] for r in rows.values()])),
            "subject_rows": rows,
        }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "pilot_clean_cv_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED clean decoder pilot (development only)", "",
             "Four-fold pooled trial predictions; only three eligible pilot subjects. This is not external confirmation.", "",
             "| Family | Clean macro-F1 | Majority macro-F1 |", "|---|---:|---:|"]
    for family, row in summary["families"].items():
        lines.append(f"| {family} | {row['mean_clean_macro_f1']:.4f} | "
                     f"{row['mean_majority_macro_f1']:.4f} |")
    lines.append("")
    (args.output_root / "pilot_clean_cv_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
