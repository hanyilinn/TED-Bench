#!/usr/bin/env python3
"""Summarize the locked two-subject waveform development screen.

Development sessions are averaged within subject before any gate is applied.
The script deliberately performs selection only; it does not attach inferential
p-values to the two-subject development set.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


PARTS = (2, 8, 17, 23)
CLASSIFIERS = ('TSception', 'DeepConvNet')
METRIC = 'macro-f1'


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def source_manifest(root: Path, part: int) -> dict:
    path = root / 'dep' / f'dep_{part}' / 'manifest.json'
    obj = load_json(path)
    if obj.get('status') != 'complete':
        raise RuntimeError(f'incomplete source: {path}: {obj.get("status")}')
    return obj


def subject_mean(rows: list[dict], value: str) -> dict[int, float]:
    grouped: dict[int, list[float]] = {}
    for row in rows:
        grouped.setdefault(row['subject'], []).append(float(row[value]))
    return {subject: mean(values) for subject, values in grouped.items()}


def summary(rows: list[dict], value: str) -> dict:
    values = subject_mean(rows, value)
    return {
        'mean': mean(values.values()),
        'positive_subjects': sum(v > 0 for v in values.values()),
        'n_subjects': len(values),
        'subject_values': {str(k + 1): v for k, v in sorted(values.items())},
    }


def baseline_rows(root: Path, classifiers, protocol: str) -> list[dict]:
    rows = []
    for part in PARTS:
        m = source_manifest(root, part)
        subject = (part - 1) % 15
        session = (part - 1) // 15
        for clf in classifiers:
            cells = m['results'][clf][protocol]
            clean = float(cells['clean'][METRIC])
            noisy = [float(v[METRIC]) for k, v in cells.items()
                     if k.startswith('noisy_')]
            for den in ('EEGDnet', 'EEGIFNet', 'SimpleCNN'):
                den_vals = [float(v[METRIC]) for k, v in cells.items()
                            if k.startswith(f'den_{den}_')]
                if len(noisy) != 12 or len(den_vals) != 12:
                    raise RuntimeError((part, clf, den, len(noisy), len(den_vals)))
                noisy_mean = mean(noisy)
                den_mean = mean(den_vals)
                rows.append({
                    'part': part, 'subject': subject, 'session': session,
                    'classifier': clf, 'denoiser': den, 'alpha': 1.0,
                    'clean': clean, 'noisy': noisy_mean, 'processed': den_mean,
                    'degradation': clean - noisy_mean,
                    'recovery': den_mean - noisy_mean,
                })
    return rows


def alpha_rows(source_root: Path, alpha_root: Path, classifiers,
               protocol: str) -> list[dict]:
    rows = []
    for part in PARTS:
        src = source_manifest(source_root, part)
        subject = (part - 1) % 15
        session = (part - 1) // 15
        for clf in classifiers:
            path = (alpha_root / 'seed' / 'dep' / f'dep_{part}' / clf /
                    'manifest.json')
            m = load_json(path)
            if m.get('status') != 'complete':
                raise RuntimeError(f'alpha audit failed/incomplete: {path}: '
                                   f'{m.get("status")}')
            clean = float(src['results'][clf][protocol]['clean'][METRIC])
            for cell_id, values in m['results'].items():
                den = cell_id.split('|', 1)[0]
                noisy = float(values['0'][METRIC])
                for alpha, metrics in values.items():
                    processed = float(metrics[METRIC])
                    rows.append({
                        'part': part, 'subject': subject, 'session': session,
                        'classifier': clf, 'denoiser': den,
                        'alpha': float(alpha), 'clean': clean, 'noisy': noisy,
                        'processed': processed,
                        'degradation': clean - noisy,
                        'recovery': processed - noisy,
                    })
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    output = []
    keys = sorted({(r['classifier'], r['alpha']) for r in rows})
    for clf, alpha in keys:
        subset = [r for r in rows
                  if r['classifier'] == clf and r['alpha'] == alpha]
        # Average condition cells and denoisers inside each session first.
        part_rows = []
        for part in PARTS:
            vals = [r for r in subset if r['part'] == part]
            part_rows.append({
                'subject': (part - 1) % 15,
                'clean': mean(r['clean'] for r in vals),
                'degradation': mean(r['degradation'] for r in vals),
                'recovery': mean(r['recovery'] for r in vals),
            })
        clean = summary(part_rows, 'clean')
        degradation = summary(part_rows, 'degradation')
        recovery = summary(part_rows, 'recovery')
        den_means = {}
        denoisers = sorted({r['denoiser'] for r in subset})
        for den in denoisers:
            vals = [r for r in subset if r['denoiser'] == den]
            den_parts = []
            for part in PARTS:
                pv = [r['recovery'] for r in vals if r['part'] == part]
                den_parts.append({'subject': (part - 1) % 15,
                                  'recovery': mean(pv)})
            den_means[den] = summary(den_parts, 'recovery')['mean']
        passed = (
            clean['mean'] >= 0.45 and
            degradation['mean'] >= 0.03 and
            recovery['mean'] >= 0.015 and
            recovery['positive_subjects'] == 2 and
            sum(v > 0 for v in den_means.values()) >= 2
        )
        output.append({
            'classifier': clf, 'alpha': alpha,
            'clean': clean, 'degradation': degradation,
            'recovery': recovery, 'denoiser_recovery': den_means,
            'development_gate_pass': passed,
        })
    return output


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--alpha-root', type=Path)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--classifiers', nargs='+', choices=CLASSIFIERS,
                   default=list(CLASSIFIERS))
    p.add_argument('--protocol', choices=['frozen_clean', 'noise_augmented'],
                   default='frozen_clean')
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = (alpha_rows(args.source_root, args.alpha_root, args.classifiers,
                           args.protocol)
                if args.alpha_root else
                baseline_rows(args.source_root, args.classifiers,
                              args.protocol))
    agg = aggregate(raw_rows)
    selected = {}
    for clf in args.classifiers:
        candidates = [r for r in agg
                      if r['classifier'] == clf and r['development_gate_pass']]
        selected[clf] = (max(candidates,
                             key=lambda r: (r['recovery']['mean'],
                                            r['clean']['mean'], -r['alpha']))
                         if candidates else None)

    payload = {'parts': list(PARTS), 'independent_unit': 'subject',
               'development_only': True, 'protocol': args.protocol,
               'aggregates': agg,
               'selected': selected}
    (args.out_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2), encoding='utf-8')
    with (args.out_dir / 'rows.csv').open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)

    lines = ['# Emotion waveform development screen', '',
             'Exploratory selection only; sessions are averaged within subject.', '',
             '| Classifier | Alpha | Clean | Degradation | Recovery | Positive subjects | Positive denoisers | Gate |',
             '|---|---:|---:|---:|---:|---:|---:|:---:|']
    for row in agg:
        pos_den = sum(v > 0 for v in row['denoiser_recovery'].values())
        den_total = len(row['denoiser_recovery'])
        lines.append(
            f"| {row['classifier']} | {row['alpha']:.2f} | "
            f"{row['clean']['mean']:.4f} | {row['degradation']['mean']:.4f} | "
            f"{row['recovery']['mean']:.4f} | "
            f"{row['recovery']['positive_subjects']}/2 | {pos_den}/{den_total} | "
            f"{'PASS' if row['development_gate_pass'] else 'FAIL'} |")
    lines.extend(['', '## Selected', ''])
    for clf in args.classifiers:
        row = selected[clf]
        lines.append(f'- {clf}: ' + ('none' if row is None else
                     f"alpha={row['alpha']:.2f}, recovery={row['recovery']['mean']:.4f}"))
    (args.out_dir / 'REPORT.md').write_text('\n'.join(lines) + '\n',
                                                  encoding='utf-8')


if __name__ == '__main__':
    main()
