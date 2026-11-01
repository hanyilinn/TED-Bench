#!/usr/bin/env python3
"""Signal-domain (A2) probe for the Stage-1 fine-tuned denoiser variants.

``emotion_libeer/signal_quality_sampling.py`` scores the *published* denoisers
on a spread of dep parts.  It answers A2 for the base grid, and the answer is
negative: on SEED the published denoisers drop CC against the clean waveform
from 0.8014 (raw-noisy) to 0.4444 and move SNR by -4.84 dB, while the same
denoisers on MI data sit at CC 0.64-0.85 with SNR_improvement +1.6...+4.9 dB.
This script asks the same question of the feature-preserving checkpoints.

Differences from signal_quality_sampling.py, both deliberate:

* it scores each part's **TEST trials** (read from build_ft_corpus.py's
  splits.json), not a spread of arbitrary trials, because the fine-tuned
  checkpoints were trained on that part's train/val partition -- scoring a
  train trial would be a leak;
* it evaluates several task tags side by side (base fine-tune, and each
  feature-preserving variant) so the A/B is on identical waveforms;
* it also runs an **identity probe** by default: the same checkpoint is applied
  to the *clean* trial with no injected field, and the output is scored against
  the clean input.  Every departure from CC = 1 is pure operator-intrinsic
  damage.  Stage-0 measured CC 0.407 for the pretrained denoiser on clean SEED
  EEG, which is the clearest statement of the domain mismatch, and any
  fine-tune claiming to repair the mismatch has to move this number towards 1.
  Rows are labelled `<part>|<tag>|<denoiser>|identity`.

Usage:
  CUDA_VISIBLE_DEVICES=1 python3 signal_quality_ft.py \
      --parts 8 9 22 43 --tags '' fp0.05 fp0.5 fpg0.5 \
      --noise-types EMG --snr 0 --out results/signal_quality_ft_EMG.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # emotion_libeer
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # project root

import libeer_common as lc

HERE = Path(__file__).resolve().parent
INJECT_BASE_SEED = 20240904
DENOISE_BS = 16

# The DE bands the downstream decoder consumes (index order 0..4).  A wideband
# CC/SNR verdict cannot distinguish "the denoiser low-passes everything" from
# "the denoiser destroys gamma specifically", and section 3.2 of
# EMOTION_MI_PARITY_OBJECTIVE.md says the downstream damage is a gamma effect.
# So A2 is scored per band as well as wideband.
BANDS = (('delta', 1.0, 4.0), ('theta', 4.0, 8.0), ('alpha', 8.0, 14.0),
         ('beta', 14.0, 31.0), ('gamma', 31.0, 50.0),
         # Not a DE band.  Wideband CC loss is larger than any single band's
         # loss, and classical bandpass 0.5-50 Hz costs more CC than EMG does,
         # so the sub-1 Hz drift may carry most of what A2's CC measures.  This
         # row is scored after high-passing noisy, denoised and clean alike, so
         # it isolates the EEG band the downstream decoder actually uses and
         # tests whether A2 and A1 are measuring the same thing.
         ('eeg1_50', 1.0, 50.0))


def _trial_seed(s0, sb, t, cond) -> int:
    raw = f'emotion_v1/{s0}/{sb}/{t}/{lc.condtag(cond)}'
    return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)


def _band_metrics(metrics_fn, noisy, den, clean, sfreq, order=4):
    """{'wideband': {...}, 'delta': {...}, ...} -- the same metrics per band.

    Same zero-phase Butterworth for every band so the comparison across bands is
    not a filter-order artifact, and the same filter applied to noisy, denoised
    and clean so CC and SNR_improvement stay paired.
    """
    from scipy.signal import butter, sosfiltfilt
    out = {'wideband': metrics_fn(noisy, den, clean, sfreq=sfreq)}
    nyq = sfreq / 2.0
    for name, lo, hi in BANDS:
        sos = butter(order, [lo / nyq, hi / nyq], btype='bandpass',
                     output='sos')
        flt = lambda x: sosfiltfilt(sos, x, axis=-1)   # noqa: E731
        out[name] = metrics_fn(flt(noisy), flt(den), flt(clean), sfreq=sfreq)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['seed', 'seediv'], default='seed')
    p.add_argument('--parts', type=int, nargs='+', required=True)
    p.add_argument('--tags', nargs='+', default=['', 'fp0.05', 'fp0.5'],
                   help="checkpoint task suffix; '' = the base fine-tune "
                        "(emotion_seed_p{p}); 'published' = the un-fine-tuned "
                        "shared checkpoint (seed_emotion) for reference")
    p.add_argument('--shared', action='store_true',
                   help='score the UNION-trained shared arm '
                        '(checkpoints_finetuned/emotion_seed_shared_<tag>/, '
                        'finetune_shared.py) instead of the per-part one. '
                        'Requires --tags; the row label becomes shared_<tag> '
                        'rather than p<p>_<tag>, because the two are different '
                        'claims (adaptation on one part vs one SEED-adapted '
                        'denoiser applied to all) and must never be averaged '
                        'into one column.')
    p.add_argument('--noise-types', nargs='+', default=['EMG'])
    p.add_argument('--denoisers', nargs='+', default=['EEGDnet'],
                   help='A2 is an acceptance criterion for every denoiser in '
                        'the family, so the probe takes a list.  EEGDnet alone '
                        'is the fast first read.')
    p.add_argument('--snr', type=float, nargs='+', default=[0.0])
    p.add_argument('--identity-probe', action='store_true', default=True,
                   help='also denoise the CLEAN trial (zero noise injected) and '
                        'score the output against the clean input.  This is the '
                        'operator-intrinsic distortion: with no noise present, '
                        'any departure from identity is pure damage.  Stage-0 '
                        'measured CC 0.407 for the pretrained denoiser on clean '
                        'SEED EEG, and a fine-tune that is supposed to fix the '
                        'domain mismatch has to move this number towards 1.')
    p.add_argument('--no-identity-probe', dest='identity_probe',
                   action='store_false')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--window-batch', type=int, default=0,
                   help='rows per model call in denoise_overlap_add.  Default 0 '
                        'is the one-call-per-(window, channel) path that the '
                        '2026-09-11 EMG pilot was produced with, so the historic '
                        'CSV keeps one provenance; the batched path measures '
                        '~500x faster and agrees with it to 5.1e-07 relative '
                        '(float32 rounding) -- see readout_fp005_full.sh.  It is '
                        'applied only to the fine-tuned path, which is the only '
                        'one it implements, so a --tags published row is always '
                        'scored unbatched.')
    p.add_argument('--out', type=Path,
                   default=HERE / 'results' / 'signal_quality_ft.csv')
    a = p.parse_args(argv)

    from scipy.signal import resample_poly
    from evaluation.metrics import compute_all_signal_metrics
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache

    lc.set_dataset(a.dataset)
    dmod = lc.load_libeer_modules()[1]
    injector = NoiseInjectorV2(sfreq=256.0, seed=INJECT_BASE_SEED)
    splits = json.loads((HERE / 'corpus' / a.dataset / 'splits.json').read_text())
    keys = ('CC', 'RRMSE', 'SNR_in', 'SNR_out', 'SNR_improvement')

    acc = {}          # (den_label, noise, snr) -> list of metric dicts
    for sp in a.parts:
        meta = splits[str(sp)]
        s, sb = meta['session'], meta['subject']
        trials = lc.read_subject_trials(s, sb, dmod)
        t0 = time.time()

        def _resolve(tag):
            """tag -> (task_name, use_finetuned, row label)."""
            if tag == 'published':
                return 'seed_emotion', False, f'p{sp}_published'
            if a.shared:
                if not tag:
                    raise SystemExit('[a2] --shared needs a non-empty tag: the '
                                     'checkpoint directory is '
                                     f'emotion_{a.dataset}_shared_<tag>.')
                return (f'emotion_{a.dataset}_shared_{tag}', True,
                        f'shared_{tag}')
            task = (f'emotion_{a.dataset}_p{sp}' if not tag
                    else f'emotion_{a.dataset}_p{sp}_{tag}')
            return task, True, f'p{sp}' + (f'_{tag}' if tag else '_base')

        for t in meta['test_trials']:
            raw256 = resample_poly(trials[t], 32, 25, axis=-1)
            for noise in a.noise_types:
                if a.identity_probe:
                    # Clean input, no injected field.  Everything this measures
                    # is damage the operator does on its own.
                    for tag in a.tags:
                        task, ft_flag, lab = _resolve(tag)
                        for den in a.denoisers:
                            out = denoise_overlap_add(
                                raw256[None], den, noise, task, ft_flag,
                                a.device, trial_batch_size=DENOISE_BS,
                                window_batch=(a.window_batch if ft_flag
                                              else 0))[0]
                            clear_cache()
                            for band, mv in _band_metrics(
                                    compute_all_signal_metrics, raw256, out,
                                    raw256, 256.0).items():
                                acc.setdefault((f'{lab}|{den}|identity', noise,
                                                0.0, band), []).append(mv)
                for snr in a.snr:
                    seed = _trial_seed(s, sb, t, ('noisy', noise, float(snr)))
                    field = injector.inject_dB(raw256[None], noise,
                                               snr_db=[0.0], seed=seed)['noise'][0]
                    noisy256 = raw256 + field * 10.0 ** (-0.05 * float(snr))
                    for band, mv in _band_metrics(
                            compute_all_signal_metrics, noisy256, noisy256,
                            raw256, 256.0).items():
                        acc.setdefault(('noisy', noise, float(snr), band),
                                       []).append(mv)
                    for tag in a.tags:
                        task, ft_flag, lab = _resolve(tag)
                        for den in a.denoisers:
                            denoised = denoise_overlap_add(
                                noisy256[None], den, noise, task, ft_flag,
                                a.device, trial_batch_size=DENOISE_BS,
                                window_batch=(a.window_batch if ft_flag
                                              else 0))[0]
                            clear_cache()
                            for band, mv in _band_metrics(
                                    compute_all_signal_metrics, noisy256,
                                    denoised, raw256, 256.0).items():
                                acc.setdefault((f'{lab}|{den}', noise,
                                                float(snr), band),
                                               []).append(mv)
        print(f'[a2] part {sp} (s{s} sb{sb}) {len(meta["test_trials"])} test '
              f'trials done in {time.time()-t0:.1f}s', flush=True)

    rows = []
    for (lab, noise, snr, band) in sorted(
            acc, key=lambda k: (k[1], k[2], k[0], k[3])):
        sigs = acc[(lab, noise, snr, band)]
        mean = {k: float(np.mean([x[k] for x in sigs])) for k in keys}
        rows.append((lab, noise, snr, band, mean, len(sigs)))
        print(f'{lab:20s} {noise:7s} {snr:+5.0f}dB {band:9s}  '
              + ' '.join(f'{k}={mean[k]:9.4f}' for k in keys)
              + f'  n={len(sigs)}', flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'denoiser', 'noise', 'snr', 'band']
                   + list(keys) + ['n'])
        for lab, noise, snr, band, mean, cnt in rows:
            w.writerow([a.dataset, lab, noise, f'{snr:.1f}', band]
                       + [f'{mean[k]:.6f}' for k in keys] + [cnt])
    print(f'[a2] wrote {a.out}', flush=True)


if __name__ == '__main__':
    main()
