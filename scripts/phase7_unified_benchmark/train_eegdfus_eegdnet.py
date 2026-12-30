"""Train EEGDfus (Conditional Diffusion Model) on unified EEGdenoiseNet 4-artifact arrays.

Trains strictly on <data>/pretraining/{art}_train_{input,output}.npy
with validation selection on {art}_val_{input,output}.npy and final signal audit on
{art}_test_{input,output}.npy — the EXACT SAME unified arrays used by the 11 legacy
EEGdenoiseNet baselines and STAND-Net.

Designed to run all 4 artifacts (EOG, EMG, ECG, motion) in parallel across 4 RTX 3080 GPUs.
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from mtb_eeg.denoiser.eegdfus import EEGDfusDDPM, EEGDfusDenoiser


def _eval_signal_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    diff = pred - target
    mse = float(np.mean(diff ** 2))
    num = np.sqrt(np.mean(diff ** 2, axis=-1))
    den = np.maximum(np.sqrt(np.mean(target ** 2, axis=-1)), 1e-8)
    rrmse = float(np.mean(num / den))
    snr = float(np.mean(10.0 * np.log10(np.maximum(np.mean(target ** 2, axis=-1), 1e-12) / np.maximum(np.mean(diff ** 2, axis=-1), 1e-12))))
    pc = pred - pred.mean(axis=-1, keepdims=True)
    tc = target - target.mean(axis=-1, keepdims=True)
    cc_num = np.sum(pc * tc, axis=-1)
    cc_den = np.maximum(np.sqrt(np.sum(pc ** 2, axis=-1) * np.sum(tc ** 2, axis=-1)), 1e-12)
    cc = float(np.mean(cc_num / cc_den))
    return {"mse": round(mse, 6), "rrmse": round(rrmse, 5), "snr_db": round(snr, 4), "cc": round(cc, 5)}


@torch.no_grad()
def _eval_sampler(
    model: EEGDfusDDPM,
    x_np: np.ndarray,
    y_np: np.ndarray,
    device: torch.device,
    sampler: str = "ddim",
    ddim_steps: int = 20,
    batch_size: int = 256,
) -> Dict[str, float]:
    model.eval()
    preds = []
    t0 = time.time()
    for i in range(0, len(x_np), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x_np[i : i + batch_size], dtype=np.float32)).to(device)
        if sampler == "ddpm":
            out = model.denoise_ddpm(xb, seed=0, use_amp=True)
        else:
            out = model.denoise_ddim(xb, ddim_steps=ddim_steps, seed=0, use_amp=True)
        preds.append(out.cpu().numpy())
    elapsed = time.time() - t0
    pred_arr = np.concatenate(preds, axis=0)
    m = _eval_signal_metrics(pred_arr, y_np)
    m["ms_per_window"] = round(elapsed / max(1, len(x_np)) * 1000.0, 4)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", required=True, choices=["EOG", "EMG", "ECG", "motion"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--data-root", type=Path, default=paths().data_root / "pretraining")
    ap.add_argument("--out-dir", type=Path, default=paths().weights_root / "eegdfus")
    ap.add_argument("--feats", type=int, default=64)
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--schedule", type=str, default="quadratic")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    art = args.artifact
    x_tr = np.load(args.data_root / f"{art}_train_input.npy").astype(np.float32)
    y_tr = np.load(args.data_root / f"{art}_train_output.npy").astype(np.float32)
    x_va = np.load(args.data_root / f"{art}_val_input.npy").astype(np.float32)
    y_va = np.load(args.data_root / f"{art}_val_output.npy").astype(np.float32)
    x_te = np.load(args.data_root / f"{art}_test_input.npy").astype(np.float32)
    y_te = np.load(args.data_root / f"{art}_test_output.npy").astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_va), torch.from_numpy(y_va)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = EEGDfusDDPM(
        feats=args.feats,
        signal_length=512,
        num_steps=args.num_steps,
        beta_start=0.001,
        beta_end=0.2,
        schedule=args.schedule,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / f"{art}_EEGDfus_best.pt"
    best_val_cc = -1.0
    best_epoch = 0
    best_ema_sd = None
    best_raw_sd = None
    t0 = time.time()

    print(
        f"[EEGDfus {art} GPU{args.gpu}] params={sum(p.numel() for p in model.parameters()):,} "
        f"train={len(x_tr)} val={len(x_va)} test={len(x_te)} epochs={args.epochs}",
        flush=True,
    )

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n_b = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                loss = model.training_loss(yb, xb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():
                d = args.ema_decay
                for p_ema, p_src in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(d).add_(p_src.data, alpha=1.0 - d)
            tr_loss += float(loss.item())
            n_b += 1
        sched.step()

        if ep % 10 == 0 or ep == args.epochs:
            val_sub = min(1024, len(x_va))
            m_val = _eval_sampler(ema_model, x_va[:val_sub], y_va[:val_sub], device, sampler="ddim", ddim_steps=20)
            print(
                f"[EEGDfus {art}] ep {ep:3d}/{args.epochs} tr_l1={tr_loss/max(1,n_b):.4f} "
                f"val_ddim20 CC={m_val['cc']:.4f} RRMSE={m_val['rrmse']:.4f} SNR={m_val['snr_db']:.2f}dB "
                f"t={time.time()-t0:.1f}s",
                flush=True,
            )
            if m_val["cc"] > best_val_cc:
                best_val_cc = m_val["cc"]
                best_epoch = ep
                best_ema_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                best_raw_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_ema_sd is not None and best_raw_sd is not None
    ema_model.load_state_dict(best_ema_sd)
    ema_model.to(device).eval()

    # Full held-out test comparison: DDIM-20 vs DDIM-50 vs official DDPM-50
    test_ddim20 = _eval_sampler(ema_model, x_te, y_te, device, sampler="ddim", ddim_steps=20)
    test_ddim50 = _eval_sampler(ema_model, x_te, y_te, device, sampler="ddim", ddim_steps=50)
    test_ddpm50 = _eval_sampler(ema_model, x_te, y_te, device, sampler="ddpm", ddim_steps=50)

    den = EEGDfusDenoiser(ema_model, name="EEGDfus", device=str(device), sampler="ddim", ddim_steps=20)
    den.save_checkpoint(
        ckpt_path,
        ema_state_dict=best_ema_sd,
        extra_meta={
            "artifact": art,
            "best_epoch": best_epoch,
            "best_val_cc": best_val_cc,
            "train_seconds": round(time.time() - t0, 2),
            "test_ddim20": test_ddim20,
            "test_ddim50": test_ddim50,
            "test_ddpm50": test_ddpm50,
        },
    )
    summary = {
        "artifact": art,
        "best_epoch": best_epoch,
        "train_seconds": round(time.time() - t0, 2),
        "num_parameters": int(sum(p.numel() for p in ema_model.parameters())),
        "test_ddim20": test_ddim20,
        "test_ddim50": test_ddim50,
        "test_ddpm50": test_ddpm50,
    }
    (args.out_dir / f"{art}_EEGDfus_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[EEGDfus {art} DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
