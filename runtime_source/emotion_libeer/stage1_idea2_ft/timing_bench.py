#!/usr/bin/env python3
"""Micro-benchmark: time one full-trial denoise cell (FT checkpoint) so the
S1a / prep_ft_features run cost can be planned.

Measures, on a single 256 Hz SEED test trial, denoise_overlap_add for
(EEGDnet,EOG) and (CT_DCENet,EOG) with the part-1 fine-tuned checkpoint, plus
how much the FT-cache survives across calls.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # emotion_libeer
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # project root

import libeer_common as lc

INJECT_BASE_SEED = 20240904
DENOISE_BS = 16
HERE = Path(__file__).resolve().parent


def trial_seed(s0, sb, t, cond) -> int:
    raw = f'emotion_v1/{s0}/{sb}/{t}/{lc.condtag(cond)}'
    return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda:0'
    lc.set_dataset('seed')
    MODS = lc.load_libeer_modules()
    dmod = MODS[1]
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    injector = NoiseInjectorV2(sfreq=256.0, seed=INJECT_BASE_SEED)

    splits = {int(k): v for k, v in
              json.loads((HERE / 'corpus' / 'seed' / 'splits.json').read_text()
                         ).items()}
    meta = splits[1]
    s, sb = meta['session'], meta['subject']
    t = meta['test_trials'][0]
    trials = lc.read_subject_trials(s, sb, dmod)
    raw256 = lc.resample_to_256(trials[t])
    print(f'trial t{t}: raw256 {raw256.shape} ({raw256.shape[-1]/256:.0f}s)',
          flush=True)

    seed = trial_seed(s, sb, t, ('noisy', 'EOG', 0.0))
    field = injector.inject_dB(raw256[None], 'EOG', snr_db=[0.0],
                               seed=seed)['noise'][0]
    noisy = raw256 + field

    for den in ('EEGDnet', 'CT_DCENet'):
        t0 = time.time()
        out = denoise_overlap_add(noisy[None], den, 'EOG',
                                  f'emotion_seed_p1', True, dev,
                                  trial_batch_size=DENOISE_BS)[0]
        dt1 = time.time() - t0
        # second call same model (ft-cache warm) to measure steady-state
        t0 = time.time()
        out2 = denoise_overlap_add(noisy[None], den, 'EOG',
                                   f'emotion_seed_p1', True, dev,
                                   trial_batch_size=DENOISE_BS)[0]
        dt2 = time.time() - t0
        print(f'{den}: cold={dt1:.1f}s warm={dt2:.1f}s '
              f'shape={out.shape}', flush=True)


if __name__ == '__main__':
    main()
