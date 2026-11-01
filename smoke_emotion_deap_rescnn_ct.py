#!/usr/bin/env python3
"""One-window load/gradient check for both DEAP extension architectures."""
from pathlib import Path
import sys

import torch


PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "denoisers"))
from denoisers.finetune import _load_pretrained, _model_forward  # noqa: E402


def main():
    torch.set_num_threads(1)
    for model_name in ("ResCNN", "CT_DCENet"):
        model = _load_pretrained(model_name, "EOG", torch.device("cpu"))
        model.train()
        x = torch.randn(1, 1, 512, requires_grad=True)
        out = _model_forward(model, model_name, x)
        if out.shape != (1, 512) or not torch.isfinite(out).all():
            raise RuntimeError(f"invalid output: {model_name} {out.shape}")
        out.square().mean().backward()
        n = sum(p.grad is not None for p in model.parameters())
        if n == 0:
            raise RuntimeError(f"no trainable gradients: {model_name}")
        print(f"{model_name}: output={tuple(out.shape)} "
              f"gradient_parameters={n}", flush=True)


if __name__ == "__main__":
    main()
