"""Train MTGNet on unified EEGdenoiseNet 4-artifact arrays (EOG, EMG, ECG, motion).

Trains strictly on <data>/pretraining/{art}_{train,val,test}_{input,output}.npy
using the paper's exact setup (Adam lr=1e-3, CosineAnnealingLR, STFT 256/32, Eq. 4-6 & 11
multi-domain loss + Guidance Network noise-severity CE supervision) with bfloat16 AMP on RTX 3080.
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from mtb_eeg.denoiser.mtgnet import MTGNet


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
    cc = float(np.mean(np.sum(pc * tc, axis=-1) / np.maximum(np.sqrt(np.sum(pc ** 2, axis=-1) * np.sum(tc ** 2, axis=-1)), 1e-12)))
    return {"mse": round(mse, 6), "rrmse": round(rrmse, 5), "snr_db": round(snr, 4), "cc": round(cc, 5)}


@torch.no_grad()
def _eval_model(model: MTGNet, x_np: np.ndarray, y_np: np.ndarray, device: torch.device, batch_size: int = 128) -> Dict[str, float]:
    model.eval()
    preds = []
    t0 = time.time()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    for i in range(0, len(x_np), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x_np[i : i + batch_size], dtype=np.float32)).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            out = model(xb)
        preds.append(out.float().cpu().numpy())
    elapsed = time.time() - t0
    m = _eval_signal_metrics(np.concatenate(preds, axis=0), y_np)
    m["ms_per_window"] = round(elapsed / max(1, len(x_np)) * 1000.0, 4)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", required=True, choices=["EOG", "EMG", "ECG", "motion"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--data-root", type=Path, default=paths().data_root / "pretraining")
    ap.add_argument("--out-dir", type=Path, default=paths().weights_root / "mtgnet")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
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
        batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True,
    )

    model = MTGNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / f"{art}_MTGNet_best.pt"
    best_val_cc = -1.0
    best_epoch = 0
    best_sd = None
    t0 = time.time()
    n_params = int(sum(p.numel() for p in model.parameters()))
    print(f"[MTGNet {art} GPU{args.gpu}] params={n_params:,} train={len(x_tr)} val={len(x_va)} test={len(x_te)}", flush=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n_b = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                out_l = model.compute_training_loss(yb, xb, train_guidance=True)
                loss = out_l["loss"]
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr_loss += float(loss.item())
            n_b += 1
        sched.step()

        if ep % 5 == 0 or ep == args.epochs:
            m_val = _eval_model(model, x_va, y_va, device)
            print(
                f"[MTGNet {art}] ep {ep:3d}/{args.epochs} loss={tr_loss/max(1,n_b):.4f} "
                f"val CC={m_val['cc']:.4f} RRMSE={m_val['rrmse']:.4f} SNR={m_val['snr_db']:.2f}dB t={time.time()-t0:.1f}s",
                flush=True,
            )
            if m_val["cc"] > best_val_cc:
                best_val_cc = m_val["cc"]
                best_epoch = ep
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(
                f"[MTGNet {art}] ep {ep:3d}/{args.epochs} loss={tr_loss/max(1,n_b):.4f} t={time.time()-t0:.1f}s",
                flush=True,
            )

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.to(device).eval()
    test_m = _eval_model(model, x_te, y_te, device)
    torch.save(
        {
            "model_name": "MTGNet",
            "state_dict": best_sd,
            "artifact": art,
            "best_epoch": best_epoch,
            "best_val_cc": best_val_cc,
            "test_metrics": test_m,
            "num_parameters": n_params,
            "train_seconds": round(time.time() - t0, 2),
        },
        str(ckpt_path),
    )
    summary = {"artifact": art, "best_epoch": best_epoch, "train_seconds": round(time.time() - t0, 2), "num_parameters": n_params, "test": test_m}
    (args.out_dir / f"{art}_MTGNet_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[MTGNet {art} DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
