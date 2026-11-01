#!/usr/bin/env python3
"""Backfill base-checkpoint denoised (den_*) features for the corpus test
trials that the dep-grid never denoised (its per-part split differs from the
pilot corpus split -> some corpus test trials were grid train/val).

Records are built for the pilot's sampled parts at 0 dB for the FT-matched
(denoiser, noise) pairs, and delegated to prepare_denoised_features.run_needs
(the same _noisy256 / denoise_overlap_add path used by the grid), which skips
cells already cached.

Usage (parts handled by this process):
  CUDA_VISIBLE_DEVICES=1 python3 stage1_idea2_ft/backfill_base_den.py \
      --parts 19 27 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # emotion_libeer
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # project root

import libeer_common as lc
import prepare_denoised_features as pdf

HERE = Path(__file__).resolve().parent
DENS = ['EEGDnet', 'CT_DCENet']


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parts', type=int, nargs='+',
                   default=[1, 10, 19, 27, 36, 45])
    p.add_argument('--noise-types', nargs='+', default=['EOG', 'EMG'])
    p.add_argument('--snr', type=float, nargs='+', default=[0.0])
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args(argv)

    pairs = [(den, noise) for noise in a.noise_types for den in DENS]
    lc.set_dataset('seed')
    splits = json.loads((HERE / 'corpus' / 'seed' / 'splits.json').read_text())
    records = []
    for pk in a.parts:
        meta = splits[str(pk)]
        s, sb = meta['session'], meta['subject']
        for t in meta['test_trials']:
            for den, noise in pairs:
                for snr in a.snr:
                    if lc.feature_exists(('denoised', den, noise, snr),
                                         s, sb, t):
                        continue
                    records.append({'kind': 'denoised', 'denoiser': den,
                                    'session0': s, 'subject0': sb,
                                    'trial0': t, 'noise': noise, 'snr': snr})
    print(f'[backfill] parts={a.parts} missing den_ cells: {len(records)}',
          flush=True)
    if not records:
        print('[backfill] nothing to do', flush=True)
        return
    pdf.run_needs(records, a.workers, a.device)
    print('[backfill] DONE', flush=True)


if __name__ == '__main__':
    main()
