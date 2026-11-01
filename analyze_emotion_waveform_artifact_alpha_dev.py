#!/usr/bin/env python3
"""Apply the prelocked artifact-specific residual-alpha development rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


PARTS = (2, 8, 17, 23)
NOISES = ('EOG', 'EMG', 'ECG', 'motion')
METRIC = 'macro-f1'


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def subj_values(rows, field):
    groups = {}
    for r in rows:
        groups.setdefault(r['subject'], []).append(r[field])
    return {k: mean(v) for k, v in groups.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--alpha-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--classifiers', nargs='+',
                   choices=['TSception', 'DeepConvNet'],
                   default=['TSception', 'DeepConvNet'])
    p.add_argument('--protocol', choices=['frozen_clean', 'noise_augmented'],
                   default='frozen_clean')
    a = p.parse_args()
    rows = []
    for part in PARTS:
        source_path = a.source_root / 'dep' / f'dep_{part}' / 'manifest.json'
        source = load(source_path)
        if source.get('status') != 'complete':
            raise RuntimeError(source_path)
        subject = (part - 1) % 15
        for clf in a.classifiers:
            alpha_path = (a.alpha_root / 'seed' / 'dep' / f'dep_{part}' /
                          clf / 'manifest.json')
            alpha_m = load(alpha_path)
            if alpha_m.get('status') != 'complete':
                raise RuntimeError(f'failed audit: {alpha_path}')
            clean = float(source['results'][clf][a.protocol]['clean'][METRIC])
            for cell, values in alpha_m['results'].items():
                denoiser, noise, _ = cell.split('|')
                noisy = float(values['0'][METRIC])
                for alpha, metric in values.items():
                    rows.append({
                        'part': part, 'subject': subject, 'classifier': clf,
                        'denoiser': denoiser, 'noise': noise,
                        'alpha': float(alpha), 'clean': clean, 'noisy': noisy,
                        'recovery': float(metric[METRIC]) - noisy,
                        'degradation': clean - noisy,
                    })

    results = {}
    for clf in a.classifiers:
        alpha_by_noise = {}
        noise_screen = {}
        for noise in NOISES:
            candidates = []
            alphas = sorted({r['alpha'] for r in rows
                             if r['classifier'] == clf and r['noise'] == noise})
            for alpha in alphas:
                q = [r for r in rows if r['classifier'] == clf and
                     r['noise'] == noise and r['alpha'] == alpha]
                sv = subj_values(q, 'recovery')
                candidates.append({
                    'alpha': alpha, 'mean_recovery': mean(sv.values()),
                    'positive_subjects': sum(v > 0 for v in sv.values()),
                    'subject_values': {str(k + 1): v for k, v in sv.items()},
                })
            best = max(candidates,
                       key=lambda x: (x['mean_recovery'], -x['alpha']))
            alpha_by_noise[noise] = best['alpha']
            noise_screen[noise] = candidates

        chosen = [r for r in rows if r['classifier'] == clf and
                  r['alpha'] == alpha_by_noise[r['noise']]]
        recovery = subj_values(chosen, 'recovery')
        clean = subj_values(chosen, 'clean')
        degradation = subj_values(chosen, 'degradation')
        den_rec = {}
        for den in sorted({r['denoiser'] for r in chosen}):
            den_rec[den] = mean(subj_values(
                [r for r in chosen if r['denoiser'] == den],
                'recovery').values())
        overall = {
            'mean_clean': mean(clean.values()),
            'mean_degradation': mean(degradation.values()),
            'mean_recovery': mean(recovery.values()),
            'positive_subjects': sum(v > 0 for v in recovery.values()),
            'n_subjects': len(recovery),
            'subject_recovery': {str(k + 1): v for k, v in recovery.items()},
            'denoiser_recovery': den_rec,
        }
        overall['development_gate_pass'] = (
            overall['mean_clean'] >= 0.45 and
            overall['mean_degradation'] >= 0.03 and
            overall['mean_recovery'] >= 0.015 and
            overall['positive_subjects'] == 2 and
            sum(v > 0 for v in den_rec.values()) >= 2)
        results[clf] = {
            'alpha_by_noise': alpha_by_noise,
            'noise_screen': noise_screen,
            'overall': overall,
        }
    payload = {
        'development_only': True,
        'protocol': a.protocol,
        'rule': 'one alpha per artifact shared across SNR and denoisers',
        'results': results,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
