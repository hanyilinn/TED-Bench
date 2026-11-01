#!/usr/bin/env python3
"""Label-free model-shape smoke test for FACED 4/8/16-second windows."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.source_root))
    from networks import TSception
    from baselines import deepConvNet

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for seconds in (4, 8, 16):
        n_time = 128 * seconds
        for decoder in ("TSception", "DeepConvNet"):
            if decoder == "TSception":
                model = TSception(num_classes=2, input_size=(1, 30, n_time),
                                  sampling_rate=128, num_T=15, num_S=15,
                                  hidden=32, dropout_rate=0.5)
            else:
                model = deepConvNet(nChan=30, nTime=n_time, nClass=2, dropoutP=0.25)
            model = model.to(device)
            x = torch.randn(2, 1, 30, n_time, device=device)
            logits = model(x)
            if logits.shape != (2, 2):
                raise RuntimeError(f"unexpected {decoder}/{seconds}s output {logits.shape}")
            logits.square().mean().backward()
            print(f"PASS {decoder} {seconds}s parameters="
                  f"{sum(p.numel() for p in model.parameters())}", flush=True)
            del model, x, logits
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
