#!/usr/bin/env python3
"""Signed band-power probe: what do the denoisers do to each sleep stage?

The stored ``signal_metrics`` use ``compute_psd_distance``, an *unsigned* log-
spectral distance -- it says how far the spectrum moved, never which way.  That
is enough to rank denoisers but not enough to explain why N3 collapses under
``denoise(clean)`` (see analysis_sleep_replay/ANALYSIS_SLEEP_N3_PROBE.md), since
a slow-wave stage has two opposite candidate mechanisms:

  suppression  the denoiser removes the delta band, and delta *is* N3 -- so the
               evidence the decoder needs is gone;
  amplification the denoiser adds low-frequency energy, and N3 is drowned.

This probe measures the direction directly.  For a sample of clean test epochs it
runs ``denoise(clean)`` exactly as the benchmark does (256 Hz round trip,
artifact-conditioned denoiser), then reports the signed per-band power ratio
``10*log10(denoised / clean)`` grouped by true sleep stage.

A negative delta ratio that is deepest for N3 is the suppression signature.

Dev/analysis tool: writes nothing into the benchmark result roots.

Usage:
  python scripts/dev_sleep_band_probe.py --dataset sleepedf78 --paradigm subject_wise \
      --split fold_01 --gpu 1 --n-epochs 600
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import run_sleep_artifact_eval as R  # noqa: E402
from denoisers.inference import clear_cache  # noqa: E402
from tasks.sleep import loader_npz as sleep  # noqa: E402
from utils.denoising_windows import denoise_overlap_add  # noqa: E402
from utils.noise_injector_v2 import NoiseInjectorV2  # noqa: E402

BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
         "beta": (13.0, 30.0), "low_gamma": (30.0, 50.0)}


def band_powers(x: np.ndarray, sfreq: float) -> Dict[str, np.ndarray]:
    """Total power per band per row of (n, time), plus the 0.5-50 Hz total.

    Sums, not means: the shares below have to be fractions of the broadband
    power, and a band's bin count differs from the broadband bin count, so a
    mean-over-bins ratio would not sum to 1 and is not a share.  The dB ratios
    are unaffected either way -- the constant cancels.
    """
    out: Dict[str, np.ndarray] = {}
    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / sfreq)
    psd = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    for name, (low, high) in BANDS.items():
        mask = (freqs >= low) & (freqs < high)
        out[name] = psd[:, mask].sum(axis=1)
    total = (freqs >= 0.5) & (freqs < 50.0)
    out["total"] = psd[:, total].sum(axis=1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(R.DATASETS), default="sleepedf78")
    parser.add_argument("--paradigm", choices=list(R.PARADIGMS), default="subject_wise")
    parser.add_argument("--split", default="fold_01")
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--n-epochs", type=int, default=600,
                        help="epochs sampled per true stage")
    parser.add_argument("--denoisers", nargs="+", default=list(R.DENOISERS))
    parser.add_argument("--noise-types", nargs="+", default=list(R.NOISE_TYPES))
    parser.add_argument("--denoise-batch-size", type=int, default=128)
    # R._load_split reads these off the namespace; they only gate split assembly,
    # which the probe keeps at its defaults (no smoke capping, no save root).
    parser.add_argument("--cache-dir", type=Path, default=R._DEFAULT_CACHE)
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--max-fit-epochs", type=int, default=None)
    parser.add_argument("--max-val-epochs", type=int, default=None)
    parser.add_argument("--max-test-epochs", type=int, default=None)
    parser.add_argument("--verify-cache-hashes", action="store_true", default=True)
    parser.add_argument("--out", type=Path,
                        default=PROJECT_ROOT / "analysis_sleep_replay"
                        / "band_probe.csv")
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    device = f"cuda:{args.gpu}"
    spec = R._resolve_split(args.dataset, args.paradigm, args.split)
    data = R._load_split(args, spec)
    X_test = np.asarray(data["X_test"], dtype=np.float32)
    y_test = np.asarray(data["y_test"], dtype=np.int64)

    # A fixed, evenly spread sample per stage keeps the probe cheap and keeps the
    # stage groups balanced regardless of how the split's priors fall out.
    rng = np.random.RandomState(2026)
    index = []
    for stage in range(sleep.N_CLASSES):
        pool = np.flatnonzero(y_test == stage)
        if pool.size == 0:
            continue
        take = min(args.n_epochs, pool.size)
        index.append(rng.choice(pool, size=take, replace=False))
    index = np.sort(np.concatenate(index))
    x = X_test[index]
    y = y_test[index]
    counts = {sleep.STAGE_NAMES[s]: int((y == s).sum())
              for s in range(sleep.N_CLASSES) if (y == s).any()}
    print(f"probe sample: {len(index)} epochs {counts}", flush=True)

    clean256 = R._to256(x)[:, None, :]
    base = band_powers(clean256[:, 0, :], R.RT_SFREQ)

    rows: List[Dict[str, Any]] = []
    for denoiser in args.denoisers:
        for noise_type in args.noise_types:
            denoised = denoise_overlap_add(
                clean256, denoiser, noise_type, args.dataset, False, device,
                trial_batch_size=args.denoise_batch_size)
            clear_cache()
            after = band_powers(denoised[:, 0, :], R.RT_SFREQ)
            for stage in range(sleep.N_CLASSES):
                mask = y == stage
                if not mask.any():
                    continue
                row: Dict[str, Any] = {
                    "denoiser": denoiser, "noise_type": noise_type,
                    "stage": sleep.STAGE_NAMES[stage], "support": int(mask.sum()),
                }
                for band in BANDS:
                    ratio = 10.0 * np.log10(
                        (after[band][mask] + 1e-12) / (base[band][mask] + 1e-12))
                    row[f"dB_{band}"] = float(np.mean(ratio))
                    # Share of the clean 0.5-50 Hz power this band carries *for
                    # this stage* -- the number that says how much a stage has to
                    # lose when that band is suppressed.
                    row[f"clean_share_{band}"] = float(np.mean(
                        base[band][mask] / (base["total"][mask] + 1e-12)))
                rows.append(row)
            del denoised
        print(f"  probed {denoiser}", flush=True)
    del clean256

    args.out.parent.mkdir(parents=True, exist_ok=True)
    columns = ["denoiser", "noise_type", "stage", "support"] + \
              [f"dB_{b}" for b in BANDS] + \
              [f"clean_share_{b}" for b in BANDS]
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {args.out}")
    _print_summary(rows)


def _print_summary(rows: List[Dict[str, Any]]) -> None:
    """Pool over denoisers and noise conditioning, per stage."""
    pooled: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list))
    for row in rows:
        for band in BANDS:
            pooled[row["stage"]][f"dB_{band}"].append(row[f"dB_{band}"])
            pooled[row["stage"]][f"share_{band}"].append(
                row[f"clean_share_{band}"])
    order = list(sleep.STAGE_NAMES.values())

    def table(title: str, template: str, unit: str) -> None:
        header = "stage      " + "".join(f"{b:>12s}" for b in BANDS)
        print(f"\n{title} [{unit}]")
        print(header)
        print("-" * len(header))
        for stage in order:
            if stage not in pooled:
                continue
            print(f"{stage:<11s}" + "".join(
                f"{np.mean(pooled[stage][template.format(band=b)]):>12.2f}"
                for b in BANDS))

    table("mean signed band-power change, denoise(clean) vs clean",
          "dB_{band}", "dB")
    table("clean band-power share (fraction of 0.5-50 Hz power)",
          "share_{band}", "frac")
    print("\nA stage whose defining band dominates its clean share AND takes a "
          "large negative dB change is one the denoiser strips by construction.")


if __name__ == "__main__":
    main()
