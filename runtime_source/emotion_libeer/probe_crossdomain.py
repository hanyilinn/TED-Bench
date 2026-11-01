#!/usr/bin/env python3
"""Stage-0 cross-domain discriminative probes for the emotion denoising grids.

Why these probes (see
analysis_emotion_artifact_eval/CROSS_DOMAIN_DENOISER_ANALYSIS_AND_PLAN.md):
the shared 5-denoiser checkpoints *restore* MI EEG (denoised CC 0.70-0.93,
positive SNR_improvement) but on SEED / SEED-IV emotion EEG push the output
*farther* from the clean reference than raw-noisy input (denoised CC 0.27-0.55,
SNR_improvement -4..-7 dB).  Two candidate causes:

  H1  the "clean" SEED / SEED-IV base is itself artifact-laden;
  H2  the base denoisers are out-of-distribution on emotion EEG and distort even
      CLEAN emotion trials (frequency-selective-attenuator behaviour already
      documented on SSVEP), independent of the injected contamination.

This probe measures the *identity* behaviour of the base denoisers on CLEAN
trials (no injection): CC / RRMSE / distortion-SNR (denoised(clean) vs clean) /
per-band log-power distance, plus lightweight intrinsic-artifact statistics of
the base (per-channel RMS, 30-50 Hz power fraction, kurtosis).  A matching
identity control on BCI-Comp-IV-2a clean trials (the in-domain regime where the
same checkpoints demonstrably restore) is included when the data are present.

Reading: if base denoisers distort clean emotion EEG much more than clean MI
EEG, H2 is confirmed and the fix is in-domain fine-tuning (user idea 2).  If
identity CC is high (clean passes through ~unchanged) while contaminated-output
CC is low, the failure is contamination-dependent and H1 becomes the stronger
lead.

Waveforms here are bit-identical to the grid: same raw reader, resample_poly
200->256, NoiseInjectorV2 field semantics, ``denoise_overlap_add`` at 256 Hz
(identical per-trial seed for noisy paths is irrelevant here because there is
NO injection).  Denoised passes use ``clear_cache()`` exactly as the prep /
sampling scripts.

Outputs (under paper_baselines/):
  {emotion_artifact,emotion_seediv_artifact}/identity_probe.csv
      rows = dataset x denoiser x noise: CC, RRMSE, SNR_out(dB), amp_ratio,
      PSD_{delta,theta,alpha,beta,low_gamma} distance, n_trials
  {emotion_artifact,emotion_seediv_artifact}/intrinsic_stats.csv
      rows = dataset: channel-median RMS (uV), 30-50 Hz power fraction,
      max-channel kurtosis over sampled CLEAN trials (H1 premise estimate).
  mi control identity rows are appended to the pinned-dataset identity_probe.csv
  under dataset='mi_bcic'.

Usage:
  CUDA_VISIBLE_DEVICES=1 python3 emotion_libeer/probe_crossdomain.py \
      --dataset seed  --parts 6
  CUDA_VISIBLE_DEVICES=2 python3 emotion_libeer/probe_crossdomain.py \
      --dataset seediv --parts 6
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import libeer_common as lc

if str(lc.PROJECT) not in sys.path:
    sys.path.insert(0, str(lc.PROJECT))

TASK = 'seed_emotion'
DENOISE_BS = 16
BANDS = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13),
         'beta': (13, 30), 'low_gamma': (30, 50)}


def sample_parts(k: int) -> list[int]:
    """k (<=45) evenly-spread 1-based dep part ids (session-major order)."""
    return [1 + round(i * (45 - 1) / (k - 1)) for i in range(k)]


def identity_metrics(denoised, clean, sfreq):
    """Distortion of denoise(clean) relative to clean (no SNR_in degeneracy)."""
    from evaluation.metrics import compute_cc, compute_rrmse, compute_snr
    from evaluation.metrics import compute_psd_distance
    m = {
        'CC': compute_cc(denoised, clean),
        'RRMSE': compute_rrmse(denoised, clean),
        # SNR_out here = 10log10(power(clean)/power(denoised-clean)): how many
        # dB of clean survive the *identity* pass (higher = less distortion).
        'SNR_out_db': compute_snr(clean, denoised - clean),
        'amp_ratio': float(
            np.sqrt(np.mean(np.square(denoised, dtype=np.float64))) /
            np.sqrt(np.mean(np.square(clean, dtype=np.float64)) + 1e-20)),
    }
    for band, val in compute_psd_distance(denoised, clean, sfreq, BANDS).items():
        m[f'PSD_{band}'] = val
    return m


def intrinsic_stats(raw200):
    """Per-CLEAN-trial artifact-ladenness (H1 premise estimate), all channels."""
    from scipy.stats import kurtosis
    from evaluation.metrics import _compute_all_band_powers
    powers = _compute_all_band_powers(raw200, 200.0, BANDS)   # per-channel
    tot = sum(powers[b] for b in BANDS) + 1e-20
    rms = np.sqrt(np.mean(np.square(raw200, dtype=np.float64), axis=-1))
    hf = float(np.mean(powers['low_gamma'] / tot))
    kurt = kurtosis(raw200, axis=-1, fisher=True)
    return {
        'rms_uv_median': float(np.median(rms)),
        'hf_frac_30_50': hf,
        'kurt_mean': float(np.mean(kurt)),
        'kurt_max': float(np.max(kurt)),
    }


def run_identity(dataset: str, parts: list[int], device: str,
                 mi_trials: int, collect):
    """Denoise CLEAN emotion trials; append identity + intrinsic metrics."""
    from scipy.signal import resample_poly
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache
    lc.set_dataset(dataset)
    MODS = lc.load_libeer_modules()
    dmod = MODS[1]
    n_trial = lc.NTRIAL

    def do_trial(raw256, tag):
        for den in lc.DENOISERS:
            for noise in lc.NOISE_TYPES:
                denoised = denoise_overlap_add(
                    raw256[None], den, noise, TASK, False, device,
                    trial_batch_size=DENOISE_BS)[0]
                clear_cache()
                row = {'dataset': tag, 'denoiser': den, 'noise': noise}
                row.update(identity_metrics(denoised, raw256, 256.0))
                row['n_trials'] = 1
                collect['identity'].append(row)

    t0 = time.time()
    for p in parts:
        s, sb = (p - 1) // 15, (p - 1) % 15
        t = (p * 3) % n_trial
        trials = lc.read_subject_trials(s, sb, dmod)
        raw200 = trials[t]
        raw256 = resample_poly(raw200, 32, 25, axis=-1)
        st = intrinsic_stats(raw200)
        st.update({'dataset': dataset, 'part': p,
                   'trial': t, 'samples': raw200.shape[-1]})
        collect['intrinsic'].append(st)
        do_trial(raw256, dataset)
        print(f'[probe] {dataset} part {p} (s{s} sb{sb} t{t}) identity done '
              f'in {time.time() - t0:.1f}s', flush=True)
        t0 = time.time()


def run_mi_control(mi_trials: int, device: str, collect):
    """Identity control on BCIC-2a clean trials (in-domain regime)."""
    if mi_trials <= 0:
        return
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache
    try:
        from tasks.mi_bci.loader import BCIC2aLoader
        loader = BCIC2aLoader()         # raises FileNotFoundError if absent
    except Exception as exc:            # noqa: BLE001  (missing data/toolkit)
        print(f'[probe] MI control skipped (loader failed): {exc!r}', flush=True)
        return
    n_denoised = 0
    t0 = time.time()
    for subj in ['A01', 'A02', 'A03']:
        try:
            X, _ = loader.load_subject_256hz_trials(subj, 'both')
        except Exception as exc:        # noqa: BLE001
            print(f'[probe] MI control skip {subj}: {exc!r}', flush=True)
            continue
        for trial in X[:mi_trials]:     # (22, 1024) @256, raw = clean ref
            for den in lc.DENOISERS:
                for noise in lc.NOISE_TYPES:
                    denoised = denoise_overlap_add(
                        trial[None], den, noise, TASK, False, device,
                        trial_batch_size=DENOISE_BS)[0]
                    clear_cache()
                    row = {'dataset': 'mi_bcic', 'denoiser': den,
                           'noise': noise}
                    row.update(identity_metrics(denoised, trial, 256.0))
                    row['n_trials'] = 1
                    collect['identity'].append(row)
                    n_denoised += 1
        print(f'[probe] mi control {subj} done '
              f'({time.time() - t0:.1f}s)', flush=True)
        t0 = time.time()
    print(f'[probe] mi control denoised cells: {n_denoised}', flush=True)


def aggregate(rows):
    """Mean each metric key over rows sharing (dataset, denoiser, noise)."""
    from collections import OrderedDict
    out = OrderedDict()
    for r in rows:
        key = (r['dataset'], r['denoiser'], r['noise'])
        out.setdefault(key, []).append(r)
    agg = []
    for (ds, den, noise), rs in out.items():
        row = {'dataset': ds, 'denoiser': den, 'noise': noise,
               'n_trials': len(rs)}
        for k in rs[0]:
            if k in ('dataset', 'denoiser', 'noise', 'n_trials'):
                continue
            row[k] = float(np.mean([x[k] for x in rs]))
        agg.append(row)
    return agg


def write_csv(path, rows):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ['dataset', 'denoiser', 'noise', 'n_trials', 'CC', 'RRMSE',
            'SNR_out_db', 'amp_ratio', 'PSD_delta', 'PSD_theta', 'PSD_alpha',
            'PSD_beta', 'PSD_low_gamma']
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f'[probe] wrote {path}', flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['seed', 'seediv'], required=True)
    p.add_argument('--parts', type=int, default=6,
                   help='dep parts to sample identity on (spread of 45); <=45')
    p.add_argument('--mi-trials', type=int, default=6,
                   help='BCIC clean trials/subject for the in-domain identity '
                        'control (0 = off)')
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args(argv)

    collect = {'identity': [], 'intrinsic': []}
    parts = sample_parts(min(a.parts, 45))
    print(f'[probe] dataset={a.dataset} parts={parts} device={a.device} '
          f'mi_trials={a.mi_trials}', flush=True)
    run_identity(a.dataset, parts, a.device, a.mi_trials, collect)
    run_mi_control(a.mi_trials, a.device, collect)

    agg = aggregate(collect['identity'])
    print(f'\n{"dataset":10s} {"den":10s} {"noise":6s} '
          f'{"CC":>7s} {"RRMSE":>7s} {"SNR_out":>8s} {"amp":>6s} '
          f'{"PSD_d":>6s} {"PSD_lg":>6s}', flush=True)
    for r in agg:
        print(f'{r["dataset"]:10s} {r["denoiser"]:10s} {r["noise"]:6s} '
              f'{r["CC"]:7.3f} {r["RRMSE"]:7.3f} {r["SNR_out_db"]:8.2f} '
              f'{r["amp_ratio"]:6.3f} {r["PSD_delta"]:6.3f} '
              f'{r["PSD_low_gamma"]:6.3f}  n={r["n_trials"]}', flush=True)

    out_dir = lc.PROJECT / 'paper_baselines' / (
        'emotion_artifact' if a.dataset == 'seed'
        else 'emotion_seediv_artifact')
    write_csv(out_dir / 'identity_probe.csv', agg)

    # intrinsic stats: dataset-level aggregate
    if collect['intrinsic']:
        import statistics
        st = {k: statistics.mean([x[k] for x in collect['intrinsic']])
              for k in ('rms_uv_median', 'hf_frac_30_50',
                        'kurt_mean', 'kurt_max')}
        with (out_dir / 'intrinsic_stats.csv').open('w', newline='') as f:
            import csv
            w = csv.DictWriter(f, fieldnames=['dataset'] + list(st))
            w.writeheader()
            w.writerow({'dataset': a.dataset, **st})
        print(f'[probe] {a.dataset} intrinsic: {st}', flush=True)
    else:
        print('[probe] no intrinsic rows', flush=True)


if __name__ == '__main__':
    main()
