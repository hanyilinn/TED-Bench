#!/usr/bin/env python3
"""Label-blind shape/gradient smoke test for FACED 2-s waveform inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from run_emotion_faced_v1_window_length_dev import make_window_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 4:
        raise ValueError("batch-size must be at least four")
    device = torch.device(args.device)
    report = {"device": str(device), "input_shape": [args.batch_size, 1, 30, 256], "models": {}}
    for name in ("TSception", "DeepConvNet"):
        torch.manual_seed(20260927)
        model = make_window_model(args.source_root, name, 256).to(device)
        x = torch.randn(args.batch_size, 1, 30, 256, device=device)
        y = model(x)
        if y.shape != (args.batch_size, 2) or not torch.isfinite(y).all():
            raise RuntimeError(f"{name}: invalid 2-s forward pass")
        loss = y.square().mean()
        loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all()
                   for p in model.parameters()):
            raise RuntimeError(f"{name}: nonfinite 2-s backward pass")
        report["models"][name] = {"output_shape": list(y.shape),
                                   "loss": float(loss.detach().cpu()),
                                   "status": "forward_backward_finite"}
        del model, x, y, loss
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
