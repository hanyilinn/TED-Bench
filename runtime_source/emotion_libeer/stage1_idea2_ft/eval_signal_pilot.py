#!/usr/bin/env python3
"""Stage-1 (idea-2) signal-domain pilot: base vs fine-tuned denoiser on SEED dep
TEST trials of the sampled parts.

For each sampled part p the FT corpus builder (build_ft_corpus.py) fixed the
classifier-train split; here the part's TEST trials (untouched by fine-tuning)
are injected with grid-identical noise (same _trial_seed / NoiseInjectorV2) and
denoised two ways:

  base : denoisers/checkpoints/{noise}_{den}_best.pkl          (task seed_emotion)
  ft   : denoisers/checkpoints_finetuned/emotion_seed_p{p}/    (task emotion_seed_p{p})

and scored with evaluation.metrics.compute_all_signal_metrics (sfreq=256, vs the
clean 256 Hz reference) -- exactly the MI-parity metric used by
signal_quality_sampling.py.  Also included: identity of each denoiser on the
CLEAN test trials (no injection), which the Stage-0 probe showed to be strongly
distorting for base checkpoints (H2 premise); if fine-tuning is doing its job the
identity CC should rise toward ~1 and SNR_improvement should turn positive on
injected trials.

Output:
  stage1_idea2_ft/results/signal_pilot.csv      per (part, trial, kind, den,
                                                noise, snr) cell
  stage1_idea2_ft/results/signal_pilot_agg.csv  mean over cells per (kind, den,
                                                noise, snr) and over snr
Usage:
  CUDA_VISIBLE_DEVICES=1 python3 emotion_libeer/stage1_idea2_ft/eval_signal_pilot.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # emotion_libeer
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # project root

import libeer_common as lc

INJECT_BASE_SEED = 20240904
TASK_BASE = 'seed_emotion'
DENOISE_BS = 16
HERE = Path(__file__).resolve().parent
DEN_PAIRS = [('EEGDnet', 'EOG'), ('EEGDnet', 'EMG'),
             ('CT_DCENet', 'EOG'), ('CT_DCENet', 'EMG')]


def trial_seed(s0, sb, t, cond) -> int:
    raw = f'emotion_v1/{s0}/{sb}/{t}/{lc.condtag(cond)}'
    return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)


def noisy256(injector, raw256, s0, sb, t, noise, snr):
    seed = trial_seed(s0, sb, t, ('noisy', noise, snr))
    field = injector.inject_dB(raw256[None], noise, snr_db=[0.0],
                               seed=seed)['noise'][0]
    return raw256 + field * 10.0 ** (-0.05 * float(snr))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['seed', 'seediv'], default='seed')
    p.add_argument('--parts', type=int, nargs='+',
                   default=[1, 10, 19, 27, 36, 45])
    p.add_argument('--noise-types', nargs='+', default=['EOG', 'EMG'])
    p.add_argument('--snr', type=float, nargs='+', default=list(lc.SNR_DB))
    p.add_argument('--segment', type=float, default=None,
                   help='denoise only a middle S-second span of each test trial '
                        '(gate mode); full trial when unset')
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args(argv)

    from evaluation.metrics import compute_all_signal_metrics
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache

    lc.set_dataset(a.dataset)
    MODS = lc.load_libeer_modules()
    dmod = MODS[1]
    injector = NoiseInjectorV2(sfreq=256.0, seed=INJECT_BASE_SEED)
    n_trial = lc.NTRIAL
    splits = {int(k): v for k, v in
              json.loads((HERE / 'corpus' / a.dataset / 'splits.json').read_text()
                         ).items()}
    keys = ('CC', 'RRMSE', 'SNR_in', 'SNR_out', 'SNR_improvement')
    rows = []

    def push(kind, den, noise, snr, sig, p, t):
        r = {'part': p, 'trial': t, 'kind': kind, 'den': den,
             'noise': noise, 'snr': snr}
        r.update({k: float(sig[k]) for k in keys})
        rows.append(r)

    n_cells = [0]
    t_last = [time.time()]
    for p in a.parts:
        meta = splits[p]
        s, sb = meta['session'], meta['subject']
        trials = lc.read_subject_trials(s, sb, dmod)
        for t in meta['test_trials']:
            raw256 = lc.resample_to_256(trials[t])
            if a.segment is not None:
                nseg = int(a.segment * 256.0)
                lo = (raw256.shape[-1] - nseg) // 2
                raw256 = raw256[:, lo:lo + nseg]
                print(f'[s1a] part {p} trial {t} -> middle {nseg}-pt '
                      f'segment ({raw256.shape[-1]/256:.0f}s)', flush=True)
            # identity on CLEAN test trial
            for den, noise in DEN_PAIRS:
                for kind, task, use_ft in (('ident_base', TASK_BASE, False),
                                           ('ident_ft', f'emotion_seed_p{p}', True)):
                    denoised = denoise_overlap_add(
                        raw256[None], den, noise, task, use_ft, a.device,
                        trial_batch_size=DENOISE_BS)[0]
                    clear_cache()
                    # identity: input is the CLEAN waveform, so input SNR is
                    # undefined (infinite); only CC/RRMSE/SNR_out (distortion of
                    # denoiser output vs clean) are meaningful.  SNR_out here
                    # == the probe's identity SNR_out_db metric.
                    sig = compute_all_signal_metrics(raw256, denoised, raw256,
                                                     sfreq=256.0)
                    sig['SNR_in'] = float('nan')
                    sig['SNR_improvement'] = float('nan')
                    push(kind, den, noise, None, sig, p, t)
                    n_cells[0] += 1
                    print(f'[s1a]  cell {n_cells[0]:3d} {kind:10s} {den:9s} '
                          f'{noise:5s} done ({time.time()-t_last[0]:6.1f}s)',
                          flush=True)
                    t_last[0] = time.time()
            # injected cells
            for noise in a.noise_types:
                for snr in a.snr:
                    nz = noisy256(injector, raw256, s, sb, t, noise, snr)
                    push('raw_noisy', '-', noise, snr,
                         compute_all_signal_metrics(nz, nz, raw256, sfreq=256.0),
                         p, t)
                    for den, _n in DEN_PAIRS:
                        if _n != noise:
                            continue
                        for kind, task, use_ft in (
                                ('base', TASK_BASE, False),
                                ('ft', f'emotion_seed_p{p}', True)):
                            de = denoise_overlap_add(
                                nz[None], den, noise, task, use_ft, a.device,
                                trial_batch_size=DENOISE_BS)[0]
                            clear_cache()
                            push(kind, den, noise, snr,
                                 compute_all_signal_metrics(nz, de, raw256,
                                                            sfreq=256.0), p, t)
                            n_cells[0] += 1
                            print(f'[s1a]  cell {n_cells[0]:3d} {kind:5s} '
                                  f'{den:9s} {noise:5s} {snr:+.0f}dB done '
                                  f'({time.time()-t_last[0]:6.1f}s)',
                                  flush=True)
                            t_last[0] = time.time()
        print(f'[s1a] part {p} (s{s} sb{sb}) test trials done', flush=True)

    # ---- per-cell CSV ----
    out_dir = HERE / 'results'
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'signal_pilot.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['part', 'trial', 'kind', 'den',
                                          'noise', 'snr'] + list(keys))
        w.writeheader()
        w.writerows(rows)
    print(f'[s1a] wrote {out_dir / "signal_pilot.csv"} ({len(rows)} rows)',
          flush=True)

    # ---- aggregate ----
    agg = OrderedDict()
    for r in rows:
        key = (r['kind'], r['den'], r['noise'], r['snr'])
        agg.setdefault(key, []).append(r)
    arows = []
    for (kind, den, noise, snr), rs in agg.items():
        row = {'kind': kind, 'den': den, 'noise': noise, 'snr': snr,
               'n_cells': len(rs)}
        row.update({k: float(np.mean([x[k] for x in rs])) for k in keys})
        arows.append(row)
    with (out_dir / 'signal_pilot_agg.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['kind', 'den', 'noise', 'snr',
                                          'n_cells'] + list(keys))
        w.writeheader()
        w.writerows(arows)
    print('\n[kind den noise snr | CC RRMSE SNR_out SNR_imp n]', flush=True)
    for r in arows:
        print(f"{r['kind']:9s} {r['den']:9s} {r['noise']:5s} "
              f"{str(r['snr']):>5s} | {r['CC']:7.3f} {r['RRMSE']:6.3f} "
              f"{r['SNR_out']:7.2f} {r['SNR_improvement']:8.2f} "
              f"n={r['n_cells']}", flush=True)
    print(f'[s1a] wrote {out_dir / "signal_pilot_agg.csv"}', flush=True)


if __name__ == '__main__':
    main()
