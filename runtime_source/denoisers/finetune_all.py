#!/usr/bin/env python3
"""
Fine-tune ALL denoisers on a specific task.
Launched by master_launch.sh — one GPU per task.

Usage:
    python denoisers/finetune_all.py --task mi_bci --device cuda:0 --epochs 10
"""
import argparse, sys, os, time
import numpy as np
import torch
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

from denoisers.finetune import finetune_one
from utils.resample import resample_to_256, segment_into_windows, TARGET_SFREQ, DENOISER_WINDOW

TASK_CONFIGS = {
    "mi_bci":   {"module": "tasks.mi_bci.loader",   "class": "BCIC2aLoader",    "sfreq": 250,  "cv": "loso"},
    "emotion":  {"module": "tasks.emotion.loader",   "class": "DEAPLoader",      "sfreq": 128,  "cv": "loso"},
    "sleep":    {"module": "tasks.sleep.loader",     "class": "SleepEDFxLoader", "sfreq": 100,  "cv": "kfold"},
    "epilepsy": {"module": "tasks.epilepsy.loader",  "class": "CHBMITLoader",    "sfreq": 256,  "cv": "kfold"},
    "erp":      {"module": "tasks.erp.loader",       "class": "ERPBciLoader",    "sfreq": 2048, "cv": "loso"},
}

NOISE_TYPES = ["EOG", "EMG", "ECG", "motion"]
MODEL_NAMES = ["FCNN", "SimpleCNN", "ResCNN", "EEGDnet"]


def prepare_task_data(task_name: str):
    """Load and preprocess task data at 256 Hz, 512-sample windows."""
    cfg = TASK_CONFIGS[task_name]
    mod = __import__(cfg["module"], fromlist=[cfg["class"]])
    LoaderCls = getattr(mod, cfg["class"])
    loader = LoaderCls()

    subjects = loader.list_subjects()
    orig_sfreq = cfg["sfreq"]

    # For efficiency, load only enough subjects to get ~50K windows for fine-tuning
    MAX_WINDOWS = 50000
    X_list, total_windows = [], 0

    # Try loading subjects until we have enough windows
    load_order = subjects.copy()
    np.random.RandomState(42).shuffle(load_order)

    for subj in load_order:
        try:
            if task_name == "mi_bci":
                X, _ = loader.load_subject_256hz(subj, "train")
            elif task_name == "emotion":
                X, _ = loader.load_subject(subj)
            else:
                X, _ = loader.load_subject(subj)

            # Ensure X is [n_windows, n_ch, 512]
            if X.ndim == 2:
                X = X[np.newaxis, :, :]
            if X.shape[-1] != DENOISER_WINDOW:
                if orig_sfreq != TARGET_SFREQ:
                    X = resample_to_256(X, orig_sfreq)
                if X.shape[-1] > DENOISER_WINDOW:
                    X = segment_into_windows(X, DENOISER_WINDOW, DENOISER_WINDOW // 2)
                elif X.shape[-1] < DENOISER_WINDOW:
                    X = np.pad(X, ((0,0),(0,0),(0,DENOISER_WINDOW-X.shape[-1])), mode="edge")

            if X.shape[-1] == DENOISER_WINDOW:
                X_list.append(X.astype(np.float32))
                total_windows += X.shape[0]

            if total_windows >= MAX_WINDOWS:
                break
        except Exception as e:
            print(f"  Warning: failed {subj}: {type(e).__name__}: {str(e)[:80]}")

    if not X_list:
        raise RuntimeError(f"No data loaded for task {task_name}")

    X_all = np.concatenate(X_list, axis=0).astype(np.float32)

    # Split train/val (90/10)
    n_val = max(int(len(X_all) * 0.1), 16)
    X_train, X_val = X_all[:-n_val], X_all[-n_val:]

    print(f"  Prepared: X_train={X_train.shape}, X_val={X_val.shape}")
    return X_train, X_val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=list(TASK_CONFIGS.keys()))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Fine-tuning ALL denoisers for {args.task} on {args.device}")
    print(f"  Epochs: {args.epochs}, LR: {args.lr}")
    print(f"  Models: {MODEL_NAMES}")
    print(f"  Noise types: {NOISE_TYPES}")

    # Load data
    X_train, X_val = prepare_task_data(args.task)

    save_dir = _PROJ_ROOT / "denoisers" / "checkpoints_finetuned" / args.task
    save_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()

    for noise_type in NOISE_TYPES:
        for model_name in MODEL_NAMES:
            try:
                finetune_one(
                    model_name, noise_type,
                    X_train, X_val,
                    device=device,
                    epochs=args.epochs,
                    lr=args.lr,
                    batch_size=256,
                    save_dir=save_dir,
                )
            except Exception as e:
                print(f"  FAILED {noise_type}/{model_name}: {e}")

    elapsed = time.time() - start_time
    print(f"\n  Fine-tuning complete in {elapsed/60:.1f} min")
    print(f"  Checkpoints saved to: {save_dir}")
    # List saved files
    for f in sorted(save_dir.glob("*.pkl")):
        print(f"    {f.name}")


if __name__ == "__main__":
    main()
