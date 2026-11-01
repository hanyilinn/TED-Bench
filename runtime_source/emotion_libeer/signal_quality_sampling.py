#!/usr/bin/env python3
"""Sampling signal-domain denoiser-quality diagnostic for the emotion grids.

The emotion grid caches only the 200 Hz DE-LDS features, so the MI-parity
signal-domain table (CC / RRMSE / SNR_improvement of denoised vs the clean
reference) is not available from the manifests.  This diagnostic re-derives it
on a deterministic ~1/10 subsample of the (trial x noise x snr) cells that the
grid actually denoised: it re-reads the raw 200 Hz trial, re-runs the exact
256 Hz noise injection + ``denoise_overlap_add`` used by
prepare_denoised_features.py (identical ``_trial_seed`` / NoiseInjectorV2, so
the waveforms here ARE the ones the classifiers were evaluated on), and scores
them with ``evaluation.metrics.compute_all_signal_metrics`` exactly as MI does
(sfreq=256, against the clean 256 Hz reference).

Output: one CSV per dataset with per-denoiser mean CC / RRMSE / SNR_in /
SNR_out / SNR_improvement over the sampled cells, plus a "noisy" reference row
(raw-noisy input, no denoiser).  Table columns mirror the MI denoising_quality
metrics so the numbers drop straight into a paper-quality table.

Usage:
  CUDA_VISIBLE_DEVICES=1 python3 emotion_libeer/signal_quality_sampling.py \
      --dataset seed  --parts 13
  CUDA_VISIBLE_DEVICES=2 python3 emotion_libeer/signal_quality_sampling.py \
      --dataset seediv --parts 13
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

import libeer_common as lc

if str(lc.PROJECT) not in sys.path:
    sys.path.insert(0, str(lc.PROJECT))

INJECT_BASE_SEED = 20240904
TASK = 'seed_emotion'
DENOISE_BS = 16


def _trial_seed(session0: int, subject0: int, trial0: int,
                cond: tuple) -> int:
    raw = f'emotion_v1/{session0}/{subject0}/{trial0}/{lc.condtag(cond)}'
    return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)


def sample_parts(k: int) -> list[int]:
    """k (<=45) evenly-spread 1-based dep part ids (session-major order)."""
    return [1 + round(i * (45 - 1) / (k - 1)) for i in range(k)]


def _noisy256(injector, raw256, s, sb, t, noise, snr):
    seed = _trial_seed(s, sb, t, ('noisy', noise, snr))
    field = injector.inject_dB(raw256[None], noise, snr_db=[0.0],
                               seed=seed)['noise'][0]
    scale = 10.0 ** (-0.05 * float(snr))
    return raw256 + field * scale


def run(dataset: str, parts: list[int], device: str):
    from scipy.signal import resample_poly
    from evaluation.metrics import compute_all_signal_metrics
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache

    lc.set_dataset(dataset)
    MODS = lc.load_libeer_modules()
    dmod = MODS[1]
    injector = NoiseInjectorV2(sfreq=256.0, seed=INJECT_BASE_SEED)
    n_trial = lc.NTRIAL

    # collected metric dicts per cell
    cells = {'noisy': [], 'denoised': {}}   # den -> list of metric dicts
    for den in lc.DENOISERS:
        cells['denoised'][den] = []
    n_den = 0

    print(f'[sig] dataset={dataset} parts={parts} device={device} '
          f'trials={len(parts)} conds/trial={len(lc.NOISE_TYPES) * len(lc.SNR_DB)}', flush=True)
    for p in parts:
        s, sb = (p - 1) // 15, (p - 1) % 15
        t = (p * 3) % n_trial          # deterministic trial slot spread
        trials = lc.read_subject_trials(s, sb, dmod)
        raw256 = resample_poly(trials[t], 32, 25, axis=-1)
        t0 = time.time()
        for noise in lc.NOISE_TYPES:
            for snr in lc.SNR_DB:
                noisy256 = _noisy256(injector, raw256, s, sb, t, noise, snr)
                cells['noisy'].append(compute_all_signal_metrics(
                    noisy256, noisy256, raw256, sfreq=256.0))
                for den in lc.DENOISERS:
                    denoised = denoise_overlap_add(
                        noisy256[None], den, noise, TASK, False, device,
                        trial_batch_size=DENOISE_BS)[0]
                    clear_cache()
                    cells['denoised'][den].append(
                        compute_all_signal_metrics(
                            noisy256, denoised, raw256, sfreq=256.0))
                    n_den += 1
        print(f'[sig] part {p} (s{s} sb{sb} t{t}) done in '
              f'{time.time() - t0:.1f}s (5 den x 12 cond)', flush=True)

    # ---- aggregate means ----
    rows = []
    for den, sigs in [('noisy', cells['noisy'])] + \
            [(d, cells['denoised'][d]) for d in lc.DENOISERS]:
        mean = {k: float(np.mean([s[k] for s in sigs]))
                for k in ('CC', 'RRMSE', 'SNR_in', 'SNR_out',
                          'SNR_improvement')}
        rows.append((den, mean, len(sigs)))
    return rows, n_den


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['seed', 'seediv'], required=True)
    p.add_argument('--parts', type=int, default=13,
                   help='number of dep parts to sample (spread of 45); <=45')
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args(argv)

    import csv
    rows, n_den = run(a.dataset, sample_parts(min(a.parts, 45)), a.device)
    keys = ('CC', 'RRMSE', 'SNR_in', 'SNR_out', 'SNR_improvement')
    print('\n[done] denoised-cells:', n_den, flush=True)
    print(f'{"den":16s} ' + ' '.join(f'{k:>12s}' for k in keys), flush=True)
    for den, mean, cnt in rows:
        print(f'{den:16s} ' + ' '.join(f'{mean[k]:12.4f}' for k in keys)
              + f'  n={cnt}', flush=True)

    out = lc.PROJECT / 'paper_baselines' / (
        'emotion_artifact' if a.dataset == 'seed'
        else 'emotion_seediv_artifact') / 'denoising_quality_sampled.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'denoiser'] + list(keys) + ['n_cells'])
        for den, mean, cnt in rows:
            w.writerow([a.dataset, den] + [f'{mean[k]:.6f}' for k in keys] + [cnt])
    print(f'[sig] wrote {out}', flush=True)


if __name__ == '__main__':
    main()
