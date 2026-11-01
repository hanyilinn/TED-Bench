#!/usr/bin/env python3
"""Subject-disjoint DEAP fine-tuning for one cross-fit fold.

The denoiser sees clean windows only from the prelocked train/validation
subjects.  Evaluation subjects are neither loaded nor used for checkpoint
selection.  Checkpoints are initialized from the independent SEED
task-preserving denoisers and saved below the experiment directory.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
import gc


MASTER_SEED = 20260926
BANDS = ((1.0, 4.0), (4.0, 8.0), (8.0, 14.0),
         (14.0, 31.0), (31.0, 50.0))


def fold_tag(value) -> str:
    value = str(value)
    return value if value.startswith("final") else f"fold{value}"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def sample_windows(x: np.ndarray, k: int) -> np.ndarray:
    """Deterministic trial-spanning sample from [trial, segment, ch, time]."""
    flat = x.reshape(-1, x.shape[-2], x.shape[-1])
    if len(flat) <= k:
        return flat
    idx = np.linspace(0, len(flat) - 1, k).astype(np.int64)
    return flat[idx]


def build_subject_union(base, source_root: Path, subjects, per_subject: int):
    arrays = []
    for subject in subjects:
        raw, _ = base.load_subject(source_root, "V", subject)
        clean = base.clean_filter(raw)
        chosen = sample_windows(clean, per_subject)
        arrays.append(chosen)
        print(f"[data] subject={subject} selected={chosen.shape}", flush=True)
    out = np.concatenate(arrays, axis=0).astype(np.float32, copy=False)
    print(f"[data] union={out.shape}", flush=True)
    return out


def band_log_power(x: torch.Tensor, fs: float = 128.0):
    spec = torch.fft.rfft(x, dim=-1)
    power = spec.real.square() + spec.imag.square()
    freqs = torch.fft.rfftfreq(x.shape[-1], d=1.0 / fs).to(x.device)
    values = []
    for lo, hi in BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        values.append(torch.log(power[:, mask].mean(-1) + 1e-8))
    return torch.stack(values, dim=-1)


def snapshot(model):
    if isinstance(model, tuple):
        return {
            "i_net": {k: v.detach().cpu().clone()
                      for k, v in model[0].state_dict().items()},
            "m_net": {k: v.detach().cpu().clone()
                      for k, v in model[1].state_dict().items()},
        }
    return {k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()}


def restore(model, state):
    if isinstance(model, tuple):
        model[0].load_state_dict(state["i_net"])
        model[1].load_state_dict(state["m_net"])
    else:
        model.load_state_dict(state)


def save_for_inference(model_name: str, noise: str, state: dict,
                       save_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)
    if model_name == "EEGIFNet":
        torch.save(state["i_net"], save_dir / f"{noise}_INet_finetuned.pkl")
        torch.save(state["m_net"], save_dir / f"{noise}_MNet_finetuned.pkl")
        torch.save(state, save_dir / f"{noise}_EEGIFNet_finetuned.pkl")
    else:
        torch.save(state, save_dir / f"{noise}_{model_name}_finetuned.pkl")


def load_initial_model(project_root: Path, task_name: str, model_name: str,
                       noise: str, device: torch.device):
    import denoisers.inference_finetuned as inf
    inf._FINETUNED_DIR = project_root / "denoisers" / "checkpoints_finetuned"
    inf.clear_ft_cache()
    model = inf._load_ft_model(model_name, noise, task_name, device)
    if isinstance(model, tuple):
        model[0].train(); model[1].train()
    else:
        model.train()
    return model


def train_one(base, args, model_name: str, noise: str,
              train_x: np.ndarray, val_x: np.ndarray, device: torch.device):
    project_root = args.experiment_root.parents[1]
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(project_root / "denoisers"))
    import denoisers.finetune as ft
    from denoisers.finetune import _model_forward, _validate
    from utils.noise_injector_v2 import NoiseInjectorV2

    stable = zlib.crc32(f"{args.fold}/{model_name}/{noise}".encode()) % 100000
    seed = MASTER_SEED + stable
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = load_initial_model(
        project_root, args.init_task, model_name, noise, device)
    params = [p for m in (model if isinstance(model, tuple) else (model,))
              for p in m.parameters() if p.requires_grad]
    opt = torch.optim.RMSprop(params, lr=args.lr, alpha=0.9)
    mse = nn.MSELoss()
    val_injector = NoiseInjectorV2(
        sfreq=128.0, seed=seed, artifact_partition="validation",
        channel_names=list(base.CHANNELS))
    val_loader = ft._prepare_val_loader(
        val_x, val_injector, noise, args.batch_size)
    best = float("inf")
    best_state = None
    history = []
    t0 = time.time()
    for epoch in range(args.epochs):
        injector = NoiseInjectorV2(
            sfreq=128.0, seed=seed + epoch * 1000,
            artifact_partition="train", channel_names=list(base.CHANNELS))
        loader = ft._prepare_batch(
            train_x, injector, noise, args.batch_size)
        accum = np.zeros(4, dtype=np.float64)
        batches = 0
        for noisy, clean in loader:
            noisy = noisy.to(device)
            clean = clean.to(device)
            opt.zero_grad(set_to_none=True)
            out = _model_forward(model, model_name, noisy)
            identity = _model_forward(model, model_name, clean.unsqueeze(1))
            l_den = mse(out, clean)
            l_band = mse(band_log_power(out), band_log_power(clean))
            l_id = mse(identity, clean)
            l_diff = mse(out[:, 1:] - out[:, :-1],
                         clean[:, 1:] - clean[:, :-1])
            loss = (l_den + args.lam_band * l_band + args.lam_id * l_id +
                    args.lam_diff * l_diff)
            loss.backward()
            opt.step()
            accum += [float(l_den.detach()), float(l_band.detach()),
                      float(l_id.detach()), float(l_diff.detach())]
            batches += 1
        val = _validate(model, model_name, val_loader, device)
        if val < best:
            best = val
            best_state = snapshot(model)
        means = accum / max(batches, 1)
        row = {
            "epoch": epoch + 1, "val_mse": val,
            "denoise_mse": float(means[0]), "band_mse": float(means[1]),
            "identity_mse": float(means[2]), "difference_mse": float(means[3]),
        }
        history.append(row)
        print(
            f"[ft] fold={args.fold} {model_name}/{noise} "
            f"epoch={epoch+1}/{args.epochs} val={val:.6f} best={best:.6f} "
            f"den={means[0]:.5f} band={means[1]:.5f} "
            f"id={means[2]:.5f} diff={means[3]:.5f}", flush=True)
    if best_state is None:
        raise RuntimeError("fine-tuning produced no checkpoint")
    restore(model, best_state)
    save_dir = args.experiment_root / "checkpoints" / fold_tag(args.fold)
    save_for_inference(model_name, noise, best_state, save_dir)
    record = {
        "status": "complete", "fold": args.fold,
        "model": model_name, "noise": noise, "seed": seed,
        "train_subjects": args.train_subjects,
        "validation_subjects": args.validation_subjects,
        "heldout_subjects": args.heldout_subjects,
        "train_shape": list(train_x.shape), "validation_shape": list(val_x.shape),
        "initialization_task": args.init_task,
        "sampling_rate_hz": 128.0, "epochs": args.epochs,
        "learning_rate": args.lr, "batch_size": args.batch_size,
        "lambda_band": args.lam_band, "lambda_identity": args.lam_id,
        "lambda_difference": args.lam_diff, "best_validation_mse": best,
        "elapsed_seconds": time.time() - t0, "history": history,
    }
    base.atomic_json(
        args.experiment_root / "train_manifests" / fold_tag(args.fold) /
        f"{noise}_{model_name}.json", record)
    print(f"[ft] COMPLETE fold={args.fold} {model_name}/{noise}", flush=True)
    del model, val_loader
    gc.collect()
    torch.cuda.empty_cache()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--experiment-root", type=Path, required=True)
    p.add_argument("--base-code", type=Path, required=True)
    p.add_argument("--fold", required=True)
    p.add_argument("--train-subjects", type=int, nargs="+", required=True)
    p.add_argument("--validation-subjects", type=int, nargs="+", required=True)
    p.add_argument("--heldout-subjects", type=int, nargs="+", required=True)
    p.add_argument("--models", nargs="+", default=["EEGDnet", "EEGIFNet", "SimpleCNN"])
    p.add_argument("--noise-types", nargs="+", default=["EOG", "EMG", "ECG", "motion"])
    p.add_argument("--init-task", default="emotion_seed_shared_sh4k_b02_id5_v1")
    p.add_argument("--train-windows-per-subject", type=int, default=400)
    p.add_argument("--validation-windows-per-subject", type=int, default=300)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lam-band", type=float, default=0.2)
    p.add_argument("--lam-id", type=float, default=5.0)
    p.add_argument("--lam-diff", type=float, default=0.1)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    all_sets = [set(args.train_subjects), set(args.validation_subjects),
                set(args.heldout_subjects)]
    if any(all_sets[i] & all_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise SystemExit("train, validation and heldout subjects must be disjoint")
    base = load_module("deap_v1_base", args.base_code)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_x = build_subject_union(
        base, args.source_root, args.train_subjects,
        args.train_windows_per_subject)
    val_x = build_subject_union(
        base, args.source_root, args.validation_subjects,
        args.validation_windows_per_subject)
    for model in args.models:
        for noise in args.noise_types:
            out = (args.experiment_root / "train_manifests" /
                   fold_tag(args.fold) / f"{noise}_{model}.json")
            if out.exists() and json.loads(out.read_text(encoding="utf-8")).get("status") == "complete":
                print(f"[ft] skip existing fold={args.fold} {model}/{noise}", flush=True)
                continue
            train_one(base, args, model, noise, train_x, val_x, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
