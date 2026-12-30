"""Pretrain the eight reproduced denoisers on paired EEGdenoiseNet arrays."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from model_factory import ARTIFACTS, NEW_REPRO_8_MODELS, forward_1d_model, instantiate_model
from train_diff_adn_eegdnet import _eval_signal_metrics


def _recipe(optimizer, lr, weight_decay, scheduler, batch_size, epochs, *,
            amp=True, ema=False, infer_batch=256, **kwargs):
    return dict(optimizer=optimizer, lr=lr, weight_decay=weight_decay, scheduler=scheduler,
                batch_size=batch_size, epochs=epochs, amp=amp, ema=ema,
                grad_clip=1.0, infer_batch=infer_batch, **kwargs)


RECIPE_DEFAULTS = {
    "DenoiseMamba": _recipe("adamw", 1e-3, 1e-4, "plateau", 128, 60),
    "ASNet": _recipe("adam", 5e-4, 0., "cosine", 64, 80),
    "EORNet": _recipe("adam", 1e-4, 0., "cosine", 64, 60, betas=(0.9, 0.99)),
    "MSTPNet": _recipe("adam", 3e-4, 0., "cosine", 64, 60, infer_batch=128),
    "EDGeNet": _recipe("adamw", 5e-4, 1e-2, "plateau", 256, 80, amp=False),
    "BGMSCA": _recipe("adam", 1e-4, 0., "cosine", 64, 80),
    "E4D": _recipe("adamw", 5e-4, 1e-4, "cosine", 128, 80, ema=True, ema_decay=.995, infer_batch=128),
    "TaskEEGDiT": _recipe("adamw", 3e-4, 1e-4, "cosine", 128, 80, ema=True, ema_decay=.995, infer_batch=128),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=",".join(NEW_REPRO_8_MODELS))
    parser.add_argument("--artifacts", default=",".join(ARTIFACTS))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--data-root", type=Path,
                        default=paths().data_root / "pretraining")
    parser.add_argument("--mtb-root", type=Path, default=package_root())
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--val-max-samples", type=int, default=512)
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    for key, choices in (("models", NEW_REPRO_8_MODELS), ("artifacts", ARTIFACTS)):
        selection = tuple(dict.fromkeys(x.strip() for x in getattr(args, key).split(",")))
        if not set(selection).issubset(choices):
            parser.error(f"--{key} must be a subset of {choices}")
        setattr(args, key, selection)
    for key in ("epochs", "batch_size", "lr", "val_every"):
        value = getattr(args, key)
        if value is not None and not 0 < value < float("inf"):
            parser.error(f"{key} must be positive")
    if args.val_max_samples < 0:
        parser.error("--val-max-samples must be nonnegative")
    return args


def _atomic(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _pairs(root, art, split):
    x, y = (np.load(root / f"{art}_{split}_{side}.npy", allow_pickle=False).astype(np.float32, copy=False)
            for side in ("input", "output"))
    if x.shape != y.shape or x.shape[1:] != (512,) or not len(x):
        raise ValueError(f"Expected paired nonempty [N, 512] arrays for {art}/{split}")
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def evaluate(model, name, pair, device, batch, amp_on):
    model.eval()
    x, y = pair
    started = time.perf_counter()
    preds = [forward_1d_model(model, name, xb.to(device), use_amp=amp_on, seed=0,
                              ode_steps=4, ode_method="heun", task_ddim_steps=10,
                              task_ddim_eta=0.).float().cpu() for xb in x.split(batch)]
    elapsed = time.perf_counter() - started
    metrics = _eval_signal_metrics(torch.cat(preds).numpy(), y.numpy())
    if not all(np.isfinite(v) for v in metrics.values()):
        raise FloatingPointError(f"Nonfinite evaluation for {name}")
    metrics["ms_per_window"] = round(1000 * elapsed / len(x), 4)
    return metrics


def _snapshot(model):
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def train_one(args, name, art, device):
    folder = (paths().weights_root if args.mtb_root.resolve() == package_root() else args.mtb_root / "weights") / name.lower()
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / f"{art}_{name}_best.pt"
    report = folder / f"{art}_{name}_summary.json"
    if args.skip_existing and all(p.is_file() and p.stat().st_size for p in (checkpoint, report)):
        print(f"Skipping {name}/{art}", flush=True)
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cfg = RECIPE_DEFAULTS[name].copy()
    cfg.update({k: getattr(args, k) for k in ("epochs", "lr", "batch_size") if getattr(args, k) is not None})
    train = TensorDataset(*_pairs(args.data_root, art, "train"))
    loader = DataLoader(train, batch_size=cfg["batch_size"], shuffle=True, pin_memory=device.type == "cuda")
    val = _pairs(args.data_root, art, "val")
    if name in ("E4D", "TaskEEGDiT") and args.val_max_samples:
        val = tuple(t[:args.val_max_samples] for t in val)

    model = instantiate_model(name, args.mtb_root, device)
    ema = copy.deepcopy(model).requires_grad_(False).eval() if cfg["ema"] else None
    predictor = ema if ema is not None else model
    optimizer = torch.optim.AdamW if cfg["optimizer"] == "adamw" else torch.optim.Adam
    opt = optimizer(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                    betas=cfg.get("betas", (.9, .999)))
    plateau = cfg["scheduler"] == "plateau"
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt) if plateau else
             torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"]))
    amp_on = cfg["amp"] and device.type == "cuda"
    use_bf16 = amp_on and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_on and not use_bf16))

    best_cc = float("-inf")
    started = time.perf_counter()
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_on, dtype=amp_dtype):
                if name == "E4D":
                    loss = model.training_loss(yb, xb)
                elif name == "TaskEEGDiT":
                    loss = model.training_loss(yb, xb, lambda_style=.001, lambda_content=0.)
                else:
                    loss = F.mse_loss(model(xb), yb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss for {name}/{art} at epoch {ep}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                with torch.no_grad():
                    for dst, param in zip(ema.parameters(), model.parameters()):
                        dst.lerp_(param, 1. - cfg["ema_decay"])
                    for dst, buf in zip(ema.buffers(), model.buffers()):
                        dst.copy_(buf)
        if not plateau:
            sched.step()
        if ep == 1 or ep % args.val_every == 0 or ep == cfg["epochs"]:
            metrics = evaluate(predictor, name, val, device, cfg["infer_batch"], amp_on)
            if plateau:
                sched.step(metrics["mse"])
            print(f"[{name}/{art}] epoch {ep} val CC={metrics['cc']:.5f}", flush=True)
            if metrics["cc"] > best_cc:
                best_cc, best_epoch = metrics["cc"], ep
                best_sd = _snapshot(model)
                best_ema = _snapshot(ema) if ema is not None else None

    predictor.load_state_dict(best_ema or best_sd, strict=True)
    test = evaluate(predictor, name, _pairs(args.data_root, art, "test"), device, cfg["infer_batch"], amp_on)
    stats = dict(model_name=name, artifact=art, best_epoch=best_epoch, best_val_cc=best_cc,
                 test_metrics=test, num_parameters=sum(p.numel() for p in model.parameters()),
                 train_seconds=round(time.perf_counter() - started, 2))
    payload = dict(stats, state_dict=best_sd, ema_state_dict=best_ema)
    summary = json.dumps(dict(stats, test=test, recipe=cfg, val_samples=len(val[0]), seed=args.seed),
                         allow_nan=False, indent=2)
    _atomic(checkpoint, lambda p: torch.save(payload, p))
    _atomic(report, lambda p: p.write_text(summary, encoding="utf-8"))


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    for name in args.models:
        for art in args.artifacts:
            train_one(args, name, art, device)


if __name__ == "__main__":
    main()
