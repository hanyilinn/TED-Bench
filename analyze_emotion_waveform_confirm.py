#!/usr/bin/env python3
"""Subject-level confirmation analysis for locked waveform decoder rules."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


METRIC = 'macro-f1'
PRIMARY_PARTS = (1, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15,
                 16, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 29, 30)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def alpha_metric(values: dict, alpha: float) -> float:
    key = min(values, key=lambda k: abs(float(k) - alpha))
    if abs(float(key) - alpha) > 1e-9:
        raise KeyError((alpha, list(values)))
    return float(values[key][METRIC])


def bootstrap_ci(values: np.ndarray, rng, n_boot=10000):
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True)
    means = draws.mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def paired_summary(values, rng):
    x = np.asarray(values, dtype=float)
    if np.allclose(x, 0):
        stat, p = 0.0, 1.0
    else:
        stat, p = wilcoxon(x, alternative='two-sided', zero_method='wilcox')
    return {
        'n': int(len(x)), 'mean': float(x.mean()),
        'median': float(np.median(x)),
        'sd': float(x.std(ddof=1)),
        'bootstrap_mean_ci95': bootstrap_ci(x, rng),
        'positive_subjects': int((x > 0).sum()),
        'positive_fraction': float((x > 0).mean()),
        'wilcoxon_stat': float(stat), 'wilcoxon_p_two_sided': float(p),
        'paired_dz': float(x.mean() / x.std(ddof=1)) if x.std(ddof=1) else None,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    cfg = load(a.config)
    rng = np.random.default_rng(20260925)
    rows = []
    summaries = {}
    for clf, spec in cfg['models'].items():
        source_root = Path(spec['source_root'])
        alpha_root = Path(spec['alpha_root'])
        alpha_rule = spec['alpha']
        for part in PRIMARY_PARTS:
            source_path = source_root / 'dep' / f'dep_{part}' / 'manifest.json'
            alpha_path = (alpha_root / 'seed' / 'dep' / f'dep_{part}' / clf /
                          'manifest.json')
            source, am = load(source_path), load(alpha_path)
            if source.get('status') != 'complete' or am.get('status') != 'complete':
                raise RuntimeError((source_path, source.get('status'),
                                    alpha_path, am.get('status')))
            clean = float(source['results'][clf]['frozen_clean']['clean'][METRIC])
            for cell, values in am['results'].items():
                den, noise, snr_label = cell.split('|')
                alpha = (float(alpha_rule[noise]) if isinstance(alpha_rule, dict)
                         else float(alpha_rule))
                noisy = alpha_metric(values, 0.0)
                processed = alpha_metric(values, alpha)
                rows.append({
                    'classifier': clf, 'part': part,
                    'subject': (part - 1) % 15 + 1,
                    'session': (part - 1) // 15 + 1,
                    'denoiser': den, 'noise': noise, 'snr': snr_label,
                    'alpha': alpha, 'clean': clean, 'noisy': noisy,
                    'processed': processed,
                    'degradation': clean - noisy,
                    'recovery': processed - noisy,
                })

        cr = [r for r in rows if r['classifier'] == clf]
        subject_rows = []
        for subject in sorted({r['subject'] for r in cr}):
            q = [r for r in cr if r['subject'] == subject]
            subject_rows.append({
                'subject': subject,
                'clean': float(np.mean([r['clean'] for r in q])),
                'noisy': float(np.mean([r['noisy'] for r in q])),
                'processed': float(np.mean([r['processed'] for r in q])),
                'degradation': float(np.mean([r['degradation'] for r in q])),
                'recovery': float(np.mean([r['recovery'] for r in q])),
            })
        recovery = paired_summary([r['recovery'] for r in subject_rows], rng)
        degradation = paired_summary([r['degradation'] for r in subject_rows], rng)
        clean_mean = float(np.mean([r['clean'] for r in subject_rows]))
        noisy_mean = float(np.mean([r['noisy'] for r in subject_rows]))
        processed_mean = float(np.mean([r['processed'] for r in subject_rows]))
        denoisers = {}
        for den in sorted({r['denoiser'] for r in cr}):
            vals = []
            for subject in sorted({r['subject'] for r in cr}):
                q = [r['recovery'] for r in cr
                     if r['subject'] == subject and r['denoiser'] == den]
                vals.append(float(np.mean(q)))
            denoisers[den] = paired_summary(vals, rng)
        gate = {
            'clean_mean': clean_mean >= 0.45,
            'degradation_mean': degradation['mean'] >= 0.05,
            'degradation_ci_lower': degradation['bootstrap_mean_ci95'][0] > 0,
            'degradation_positive_subjects': degradation['positive_subjects'] >= 10,
            'recovery_mean': recovery['mean'] >= 0.015,
            'recovery_ci_lower': recovery['bootstrap_mean_ci95'][0] > 0,
            'recovery_wilcoxon': recovery['wilcoxon_p_two_sided'] < 0.05,
            'recovery_positive_subjects': recovery['positive_subjects'] >= 10,
            'positive_denoisers': sum(v['mean'] > 0 for v in denoisers.values()) >= 2,
        }
        summaries[clf] = {
            'locked_rule': spec, 'n_subjects': len(subject_rows),
            'mean_clean': clean_mean, 'mean_noisy': noisy_mean,
            'mean_processed': processed_mean,
            'closure_ratio': (recovery['mean'] / degradation['mean']
                              if degradation['mean'] > 0 else None),
            'degradation': degradation, 'recovery': recovery,
            'by_denoiser': denoisers, 'gate_components': gate,
            'confirmation_gate_pass_uncorrected': all(gate.values()),
            'subject_rows': subject_rows,
        }

    # Holm correction across the two preplanned decoder recovery tests.
    order = sorted(summaries, key=lambda k: summaries[k]['recovery']['wilcoxon_p_two_sided'])
    running = 0.0
    m = len(order)
    for rank, clf in enumerate(order):
        pval = summaries[clf]['recovery']['wilcoxon_p_two_sided']
        adjusted = min(1.0, (m - rank) * pval)
        running = max(running, adjusted)
        summaries[clf]['recovery']['holm_p_two_decoders'] = running
        summaries[clf]['confirmation_gate_pass_holm'] = (
            summaries[clf]['confirmation_gate_pass_uncorrected'] and
            running < 0.05)

    payload = {'schema_version': 1, 'independent_unit': 'subject',
               'primary_parts': list(PRIMARY_PARTS), 'models': summaries,
               'two_decoder_parity': all(x['confirmation_gate_pass_holm']
                                         for x in summaries.values())}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2), encoding='utf-8')
    with (a.out_dir / 'paired_cells.csv').open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


if __name__ == '__main__':
    main()
