#!/usr/bin/env python3
"""FACED development-only clean/noisy/denoised probe with frozen DEAP denoisers."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


FAMILIES = {"V_TS": ("V", "TSception"), "A_TS": ("A", "TSception"),
            "V_DC": ("V", "DeepConvNet"), "A_DC": ("A", "DeepConvNet")}
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
NOISES = ("EOG", "EMG", "ECG", "motion")


def seed_from(*parts: object) -> int:
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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
def trial_predictions(model, trials: np.ndarray, device: torch.device):
    model.eval()
    mean = trials.mean(axis=(-2, -1), keepdims=True)
    std = trials.std(axis=(-2, -1), keepdims=True)
    flat = ((trials - mean) / np.maximum(std, 1e-6)).astype(np.float32).reshape(-1, 1, 30, 512)
    chunks = []
    for start in range(0, len(flat), 128):
        chunks.append(model(torch.from_numpy(flat[start:start+128]).to(device)).cpu().numpy())
    return np.concatenate(chunks).reshape(len(trials), 8, 2).mean(axis=1).argmax(axis=1)


def evaluate(bundles: dict, data: np.ndarray, labels: dict, device: torch.device):
    out = {}
    for family, (endpoint, _) in FAMILIES.items():
        pred = np.full(28, -1, dtype=np.int64)
        for idx, model in bundles[family]:
            if np.any(pred[idx] != -1):
                raise RuntimeError("overlapping held-out trial indices")
            pred[idx] = trial_predictions(model, data[idx], device)
        if np.any(pred == -1):
            raise RuntimeError("incomplete held-out trial coverage")
        target = labels[endpoint]
        out[family] = {"macro_f1": float(f1_score(target, pred, average="macro", zero_division=0)),
                       "accuracy": float(accuracy_score(target, pred)),
                       "n_trials": 28}
    return out


def load_bundles(args, device: torch.device):
    bundles = {}
    for family, (_, decoder) in FAMILIES.items():
        folds = []
        for fold in range(4):
            path = args.model_root / family / args.subject / f"fold{fold}.pt"
            saved = torch.load(path, map_location="cpu", weights_only=False)
            model = make_model(args.source_root, decoder).to(device)
            model.load_state_dict(saved["state_dict"])
            model.eval()
            folds.append((np.asarray(saved["test_idx"], dtype=np.int64), model))
        bundles[family] = folds
    return bundles


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-root", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--denoiser-root", type=Path, required=True)
    p.add_argument("--deap-alpha-summary", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", choices=("sub-000", "sub-001", "sub-041"), required=True)
    p.add_argument("--noise", choices=NOISES, required=True)
    p.add_argument("--snr", type=float, choices=(-5.0, 0.0, 5.0), required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    torch.set_num_threads(1)
    sys.path.insert(0, str(args.benchmark_root))
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    import denoisers.inference_finetuned as inference
    inference._FINETUNED_DIR = args.denoiser_root
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    path = args.cache_root / f"{args.subject}.npz"
    with np.load(path, allow_pickle=False) as cache:
        raw = np.asarray(cache["raw_resampled_uv"], dtype=np.float32)
        clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
        channels = [str(c) for c in cache["channels"]]
        labels = {ep: np.asarray(cache[f"labels_{ep}"], dtype=np.int64) for ep in ("V", "A")}
    if raw.shape != (28, 30, 4096) or clean.shape != (28, 8, 30, 512):
        raise RuntimeError("unexpected FACED cache geometry")
    alpha = json.loads(args.deap_alpha_summary.read_text(encoding="utf-8"))["alpha_by_denoiser_noise"]
    bundles = load_bundles(args, device)
    clean_metric = evaluate(bundles, clean, labels, device)
    injector = NoiseInjectorV2(
        sfreq=128.0, seed=seed_from(20260926, "FACED", args.subject, "test_injector"),
        artifact_partition="test", split_seed=1, channel_names=channels)
    injected = injector.inject_dB(
        raw, args.noise, snr_db=[args.snr],
        seed=seed_from(20260926, "FACED", args.subject, args.noise))
    clean_cont = clean.transpose(0, 2, 1, 3).reshape(28, 30, 4096)
    mismatch = float(np.max(np.abs(injected["clean"][:28] - clean_cont)))
    if not np.allclose(injected["clean"][:28], clean_cont, rtol=2e-5, atol=2e-5):
        raise RuntimeError(f"injector clean mismatch: {mismatch}")
    noisy = np.asarray(injected["noisy"], dtype=np.float32)
    if noisy.shape != raw.shape:
        raise RuntimeError(f"unexpected noise shape: {noisy.shape}")
    to_segments = lambda x: x.reshape(28, 30, 8, 512).transpose(0, 2, 1, 3)
    noisy_metric = evaluate(bundles, to_segments(noisy), labels, device)
    cells = {}
    for denoiser in DENOISERS:
        restored = denoise_overlap_add(
            noisy, denoiser, args.noise, task_name="final12", use_finetuned=True,
            device=str(device), window_size=512, hop_size=256,
            trial_batch_size=8, window_batch=2048)
        strength = float(alpha[f"{denoiser}|{args.noise}"])
        processed = noisy + np.float32(strength) * (restored - noisy)
        cells[denoiser] = {"alpha_from_deap_development": strength,
                           "processed": evaluate(bundles, to_segments(processed), labels, device)}
        inference.clear_ft_cache()
        print(f"[probe] {args.subject} {args.noise} {args.snr:g} {denoiser}", flush=True)
    result = {"stage": "FACED development noise probe, not confirmation",
              "subject": args.subject, "noise": args.noise, "snr_db": args.snr,
              "source_cache_sha256": sha256(path),
              "deap_alpha_summary_sha256": sha256(args.deap_alpha_summary),
              "test_artifact_partition": True, "clean_filter_max_abs_mismatch": mismatch,
              "clean": clean_metric, "noisy": noisy_metric, "denoisers": cells}
    args.output_root.mkdir(parents=True, exist_ok=True)
    target = args.output_root / f"{args.subject}_{args.noise}_{args.snr:g}.json"
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for family in FAMILIES:
        degradation = clean_metric[family]["macro_f1"] - noisy_metric[family]["macro_f1"]
        recovery = float(np.mean([cell["processed"][family]["macro_f1"] -
                                  noisy_metric[family]["macro_f1"] for cell in cells.values()]))
        print(f"[probe] {args.subject} {family} degradation={degradation:.4f} "
              f"mean_recovery={recovery:.4f}", flush=True)


if __name__ == "__main__":
    main()
