#!/usr/bin/env python3
"""Materialize float32 shared-finetuned denoiser outputs for alpha blending.

The existing shared_sh8k/shared_sh8kiv result caches contain DE-LDS only.  Alpha
must be applied in signal space, so this script reruns the immutable shared
checkpoint on the canonical noisy waveform and writes both its float32 waveform
and its matching DE-LDS feature to explicitly selected isolated cache roots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
EMOTION = PROJECT / 'emotion_libeer'
sys.path[:0] = [str(EMOTION), str(PROJECT)]

import libeer_common as lc  # noqa: E402


INJECT_BASE_SEED = 20240904
DENOISE_BS = 16
WINDOW_BATCH = 256


def _trial_seed(session0, subject0, trial0, condition) -> int:
    raw = (f'emotion_v1/{session0}/{subject0}/{trial0}/'
           f'{lc.condtag(condition)}')
    return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['seed', 'seediv'], required=True)
    p.add_argument('--parts', type=int, nargs='+', required=True)
    p.add_argument('--tag', required=True,
                   help='shared checkpoint tag, e.g. sh8k or sh8kiv')
    p.add_argument('--denoiser', default='EEGDnet')
    p.add_argument('--noise-types', nargs='+', required=True)
    p.add_argument('--snr', type=float, nargs='+', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--manifest', type=Path, required=True)
    a = p.parse_args(argv)
    manifest_path = (a.manifest if a.manifest.is_absolute()
                     else Path.cwd() / a.manifest).resolve()

    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache

    lc.set_dataset(a.dataset)
    # Refuse the published roots: this extension must be additive and isolated.
    if lc.WINDOW_ROOT.name in ('emotion_waveforms_v1',
                               'emotion_waveforms_v1_seediv'):
        raise SystemExit('set EMOTION_WINDOW_ROOT to a new float32 audit root')
    if lc.FEATURE_ROOT.name in ('emotion_features_v1',
                                'emotion_features_v1_seediv'):
        raise SystemExit('set EMOTION_FEATURE_ROOT to a new audit root')

    modules = lc.load_libeer_modules()
    data_module, preprocess = modules[1], modules[-1]
    injector = NoiseInjectorV2(sfreq=256.0, seed=INJECT_BASE_SEED)
    splits = json.loads((EMOTION / 'stage1_idea2_ft' / 'corpus' /
                         a.dataset / 'splits.json').read_text())
    cond_tag = f'shared_{a.tag}'
    task = f'emotion_{a.dataset}_{cond_tag}'
    checkpoint = (PROJECT / 'denoisers/checkpoints_finetuned' / task)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    manifest = {
        'schema_version': 1,
        'pipeline_revision': 'emotion_shared_residual_waveforms_v1',
        'status': 'running',
        'started_at': datetime.now().isoformat(),
        'dataset': a.dataset,
        'parts': a.parts,
        'tag': a.tag,
        'condition_tag': cond_tag,
        'task': task,
        'checkpoint_root': str(checkpoint),
        'denoiser': a.denoiser,
        'noise_types': a.noise_types,
        'snr_levels': a.snr,
        'feature_root': str(lc.FEATURE_ROOT),
        'window_root': str(lc.WINDOW_ROOT),
        'window_dtype': 'float32',
        'records_added': 0,
        'records_skipped': 0,
        'completed_parts': [],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    def dump():
        tmp = manifest_path.with_suffix(manifest_path.suffix + '.tmp')
        tmp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        tmp.replace(manifest_path)

    dump()
    for part in a.parts:
        meta = splits[str(part)]
        session0, subject0 = meta['session'], meta['subject']
        trials = lc.read_subject_trials(session0, subject0, data_module)
        for trial0 in meta['test_trials']:
            raw256 = lc.resample_to_256(trials[trial0])
            nwin = lc.load_feature(('clean',), session0, subject0,
                                   trial0).shape[0]
            for noise in a.noise_types:
                for snr in a.snr:
                    snr = float(snr)
                    condition = ('denoised_ft', cond_tag, a.denoiser,
                                 noise, snr)
                    if (lc.window_exists(condition, session0, subject0, trial0)
                            and lc.feature_exists(condition, session0,
                                                  subject0, trial0)):
                        manifest['records_skipped'] += 1
                        continue
                    seed = _trial_seed(session0, subject0, trial0,
                                       ('noisy', noise, snr))
                    field = injector.inject_dB(
                        raw256[None], noise, snr_db=[0.0], seed=seed)['noise'][0]
                    noisy = raw256 + field * 10.0 ** (-0.05 * snr)
                    denoised = denoise_overlap_add(
                        noisy[None], a.denoiser, noise, task, True, a.device,
                        trial_batch_size=DENOISE_BS,
                        window_batch=WINDOW_BATCH)[0]
                    clear_cache()
                    denoised200 = lc.resample_to_200(denoised)
                    if denoised200.shape[-1] != trials[trial0].shape[1]:
                        raise ValueError((denoised200.shape,
                                          trials[trial0].shape))
                    if not bool(np.isfinite(denoised200).all()):
                        raise FloatingPointError(
                            f'non-finite output: p{part} t{trial0} {noise} {snr}')
                    windows = lc.raw_windows(denoised200)
                    feature = lc.extract_de_lds(denoised200, preprocess)
                    if windows.shape[0] != nwin or feature.shape[0] != nwin:
                        raise ValueError((windows.shape, feature.shape, nwin))
                    lc.save_window(windows, condition, session0, subject0,
                                   trial0, dtype='float32')
                    lc.save_feature(feature, condition, session0, subject0,
                                    trial0)
                    manifest['records_added'] += 1
                    dump()
        manifest['completed_parts'].append(part)
        dump()
        print(f'[shared-residual] part {part} complete', flush=True)

    manifest['status'] = 'complete'
    manifest['finished_at'] = datetime.now().isoformat()
    dump()
    lc.write_manifest()
    lc.write_window_manifest()
    print(f'[shared-residual] complete added={manifest["records_added"]}',
          flush=True)


if __name__ == '__main__':
    main()
