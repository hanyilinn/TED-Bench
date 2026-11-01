#!/usr/bin/env python3
"""Split shared EEGIFNet tuple checkpoints into the loader's INet/MNet files."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--noise-types", nargs="+",
                        default=["EOG", "EMG", "ECG", "motion"])
    args = parser.parse_args()

    for noise in args.noise_types:
        source = args.checkpoint_dir / f"{noise}_EEGIFNet_finetuned.pkl"
        state = torch.load(source, map_location="cpu", weights_only=True)
        if set(state) != {"i_net", "m_net"}:
            raise RuntimeError(f"unexpected EEGIFNet checkpoint keys in {source}: "
                               f"{sorted(state)}")
        outputs = {
            args.checkpoint_dir / f"{noise}_INet_finetuned.pkl": state["i_net"],
            args.checkpoint_dir / f"{noise}_MNet_finetuned.pkl": state["m_net"],
        }
        for target, substate in outputs.items():
            if target.exists():
                print(f"skip existing {target}")
                continue
            torch.save(substate, target)
            print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
