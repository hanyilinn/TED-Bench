"""Train Diff-ADN on unified EEGdenoiseNet 4-artifact arrays (EOG, EMG, ECG, motion).

Trains strictly on <data>/pretraining/{art}_{train,val,test}_{input,output}.npy
using the paper's exact optimizer (Adam lr=3e-4, betas=(0.5, 0.999), grad_clip=5.0, EMA=0.999)
and Eq. (7)-(10) diffusion-guided velocity + severity-conditioned objective.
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

from mtb_eeg.denoiser.diff_adn import DiffADN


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
def _eval_model(model: DiffADN, x_np: np.ndarray, y_np: np.ndarray, device: torch.device, batch_size: int = 512) -> Dict[str, float]:
    model.eval()
    preds = []
    t0 = time.time()
    for i in range(0, len(x_np), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x_np[i : i + batch_size], dtype=np.float32)).to(device)
        preds.append(model(xb).float().cpu().numpy())
    elapsed = time.time() - t0
    m = _eval_signal_metrics(np.concatenate(preds, axis=0), y_np)
    m["ms_per_window"] = round(elapsed / max(1, len(x_np)) * 1000.0, 4)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", required=True, choices=["EOG", "EMG", "ECG", "motion"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--data-root", type=Path, default=paths().data_root / "pretraining")
    ap.add_argument("--out-dir", type=Path, default=paths().weights_root / "diff_adn")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema-decay", type=float, default=0.999)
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
        batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True,
    )

    model = DiffADN().to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / f"{art}_Diff_ADN_best.pt"
    best_val_cc = -1.0
    best_epoch = 0
    best_ema_sd = None
    t0 = time.time()
    n_params = int(sum(p.numel() for p in model.parameters()))
    print(f"[Diff_ADN {art} GPU{args.gpu}] params={n_params:,} train={len(x_tr)} val={len(x_va)} test={len(x_te)}", flush=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n_b = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out_l = model.compute_training_loss(
                yb, xb, sfreq=256.0, is_emg=(art == "EMG"), use_gt_severity_for_stage1=(random.random() < 0.5),
            )
            loss = out_l["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            with torch.no_grad():
                d = args.ema_decay
                for pe, ps in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(d).add_(ps.data, alpha=1.0 - d)
            tr_loss += float(loss.item())
            n_b += 1
        sched.step()

        if ep % 5 == 0 or ep == args.epochs:
            m_val = _eval_model(ema_model, x_va, y_va, device)
            print(
                f"[Diff_ADN {art}] ep {ep:3d}/{args.epochs} loss={tr_loss/max(1,n_b):.4f} "
                f"val CC={m_val['cc']:.4f} RRMSE={m_val['rrmse']:.4f} SNR={m_val['snr_db']:.2f}dB t={time.time()-t0:.1f}s",
                flush=True,
            )
            if m_val["cc"] > best_val_cc:
                best_val_cc = m_val["cc"]
                best_epoch = ep
                best_ema_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    assert best_ema_sd is not None
    ema_model.load_state_dict(best_ema_sd)
    ema_model.to(device).eval()
    test_m = _eval_model(ema_model, x_te, y_te, device)
    torch.save(
        {
            "model_name": "Diff_ADN",
            "state_dict": best_ema_sd,
            "ema_state_dict": best_ema_sd,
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
    (args.out_dir / f"{art}_Diff_ADN_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Diff_ADN {art} DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
