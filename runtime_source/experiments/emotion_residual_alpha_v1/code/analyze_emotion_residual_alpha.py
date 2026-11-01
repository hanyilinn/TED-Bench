#!/usr/bin/env python3
"""Summarize audited emotion residual-alpha manifests without pseudoreplication."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _stats(values):
    x = np.asarray(values, dtype=float)
    return {
        'n': int(x.size),
        'mean': float(x.mean()) if x.size else None,
        'median': float(np.median(x)) if x.size else None,
        'std': float(x.std(ddof=1)) if x.size > 1 else None,
        'positive_fraction': float((x > 0).mean()) if x.size else None,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result-root', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--screen-min-mean', type=float, default=0.015)
    p.add_argument('--screen-min-positive-fraction', type=float, default=0.75)
    a = p.parse_args(argv)

    rows = []
    excluded = []
    for path in sorted(a.result_root.rglob('manifest.json')):
        m = json.loads(path.read_text(encoding='utf-8'))
        if m.get('status') != 'complete' or not m.get('audit_pass'):
            excluded.append({'path': str(path), 'status': m.get('status'),
                             'audit_pass': m.get('audit_pass')})
            continue
        source = json.loads(Path(m['source_manifest']).read_text(encoding='utf-8'))
        clean = float(m.get('clean_current_metric',
                            source['results'][m['classifier']]['frozen_clean']
                                  ['clean'])['macro-f1'])
        for cell_id, by_alpha in m['results'].items():
            denoiser, noise, snr_label = cell_id.split('|')
            noisy = float(by_alpha['0']['macro-f1'])
            degradation = clean - noisy
            for alpha_label, metric in by_alpha.items():
                value = float(metric['macro-f1'])
                recovery = value - noisy
                rows.append({
                    'dataset': m['dataset'],
                    'split': int(m['split']),
                    'session0': int(m['session0']),
                    'subject0': int(m['subject0']),
                    'classifier': m['classifier'],
                    'protocol': m['protocol'],
                    'denoiser': denoiser,
                    'noise': noise,
                    'snr': float(snr_label[:-2]),
                    'alpha': float(alpha_label),
                    'clean_macro_f1': clean,
                    'noisy_macro_f1': noisy,
                    'denoised_macro_f1': value,
                    'degradation': degradation,
                    'recovery': recovery,
                    'cgr': (recovery / degradation
                            if degradation > 0 else None),
                    'manifest': str(path),
                })

    a.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = a.output_dir / 'cell_results.csv'
    if rows:
        with csv_path.open('w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # Cell-level summaries are descriptive only.  The selection table below
    # first averages within each dependent split, so a longer trial does not
    # masquerade as additional independent evidence.
    cell_groups = defaultdict(list)
    split_groups = defaultdict(list)
    noise_split_groups = defaultdict(list)
    denoiser_split_groups = defaultdict(list)
    denoiser_noise_split_groups = defaultdict(list)
    for row in rows:
        if row['alpha'] == 0:
            continue
        cell_key = (row['dataset'], row['classifier'], row['protocol'],
                    row['denoiser'], row['noise'], row['alpha'])
        cell_groups[cell_key].append(row['recovery'])
        split_key = (row['dataset'], row['classifier'], row['protocol'], row['alpha'],
                     row['split'])
        split_groups[split_key].append(row['recovery'])
        noise_split_key = (row['dataset'], row['classifier'], row['protocol'],
                           row['noise'], row['alpha'], row['split'])
        noise_split_groups[noise_split_key].append(row['recovery'])
        denoiser_split_key = (
            row['dataset'], row['classifier'], row['protocol'],
            row['denoiser'], row['alpha'], row['split'])
        denoiser_split_groups[denoiser_split_key].append(row['recovery'])
        denoiser_noise_split_key = (
            row['dataset'], row['classifier'], row['protocol'],
            row['denoiser'], row['noise'], row['alpha'], row['split'])
        denoiser_noise_split_groups[denoiser_noise_split_key].append(
            row['recovery'])

    summaries = []
    for key, values in sorted(cell_groups.items()):
        rec = dict(zip(('dataset', 'classifier', 'protocol', 'denoiser',
                        'noise', 'alpha'), key))
        rec.update(_stats(values))
        summaries.append(rec)

    alpha_by_split = defaultdict(list)
    for (dataset, classifier, protocol, alpha, split), values in split_groups.items():
        alpha_by_split[(dataset, classifier, protocol, alpha)].append(
            float(np.mean(values)))
    alpha_selection = []
    for key, values in sorted(alpha_by_split.items()):
        rec = dict(zip(('dataset', 'classifier', 'protocol', 'alpha'), key))
        rec.update(_stats(values))
        rec['screen_pass'] = bool(
            rec['mean'] >= a.screen_min_mean
            and rec['positive_fraction'] >= a.screen_min_positive_fraction)
        alpha_selection.append(rec)

    winners = []
    families = sorted({(x['dataset'], x['classifier'], x['protocol'])
                       for x in alpha_selection})
    for dataset, classifier, protocol in families:
        candidates = [x for x in alpha_selection
                      if (x['dataset'], x['classifier'], x['protocol']) ==
                      (dataset, classifier, protocol) and x['screen_pass']]
        winners.append({
            'dataset': dataset,
            'classifier': classifier,
            'protocol': protocol,
            'gate_pass': bool(candidates),
            'selected_alpha': (max(candidates, key=lambda x: x['mean'])['alpha']
                               if candidates else None),
        })

    noise_alpha_by_split = defaultdict(list)
    for (dataset, classifier, protocol, noise, alpha, split), values \
            in noise_split_groups.items():
        noise_alpha_by_split[(dataset, classifier, protocol, noise, alpha)].append(
            float(np.mean(values)))
    noise_alpha_summary = []
    for key, values in sorted(noise_alpha_by_split.items()):
        rec = dict(zip(('dataset', 'classifier', 'protocol', 'noise', 'alpha'),
                       key))
        rec.update(_stats(values))
        noise_alpha_summary.append(rec)

    artifact_specific = []
    for dataset, classifier, protocol in families:
        family_rows = [x for x in noise_alpha_summary
                       if (x['dataset'], x['classifier'], x['protocol']) ==
                       (dataset, classifier, protocol)]
        noises = sorted({x['noise'] for x in family_rows})
        selected = {}
        for noise in noises:
            candidates = [x for x in family_rows if x['noise'] == noise]
            # Prefer the smaller alpha on an exact tie: it makes the least
            # intervention compatible with the development score.
            best = max(candidates, key=lambda x: (x['mean'], -x['alpha']))
            selected[noise] = best['alpha']
        split_values = defaultdict(list)
        for (ds, clf, prot, noise, alpha, split), values \
                in noise_split_groups.items():
            if ((ds, clf, prot) == (dataset, classifier, protocol)
                    and selected.get(noise) == alpha):
                split_values[split].append(float(np.mean(values)))
        combined = [float(np.mean(v)) for _, v in sorted(split_values.items())]
        rec = {
            'dataset': dataset,
            'classifier': classifier,
            'protocol': protocol,
            'alpha_by_noise': selected,
        }
        rec.update(_stats(combined))
        rec['screen_pass'] = bool(
            rec['mean'] >= a.screen_min_mean
            and rec['positive_fraction'] >= a.screen_min_positive_fraction)
        artifact_specific.append(rec)

    # Method-level summaries prevent a pooled mean across denoisers from
    # hiding an ineffective method.  These are especially important for the
    # noise-augmented rescue arm, which evaluates three generic denoisers.
    denoiser_alpha_by_split = defaultdict(list)
    for (dataset, classifier, protocol, denoiser, alpha, split), values \
            in denoiser_split_groups.items():
        denoiser_alpha_by_split[
            (dataset, classifier, protocol, denoiser, alpha)
        ].append(float(np.mean(values)))
    denoiser_alpha_summary = []
    for key, values in sorted(denoiser_alpha_by_split.items()):
        rec = dict(zip(('dataset', 'classifier', 'protocol', 'denoiser',
                        'alpha'), key))
        rec.update(_stats(values))
        rec['screen_pass'] = bool(
            rec['mean'] >= a.screen_min_mean
            and rec['positive_fraction'] >= a.screen_min_positive_fraction)
        denoiser_alpha_summary.append(rec)

    denoiser_noise_alpha_by_split = defaultdict(list)
    for (dataset, classifier, protocol, denoiser, noise, alpha, split), values \
            in denoiser_noise_split_groups.items():
        denoiser_noise_alpha_by_split[
            (dataset, classifier, protocol, denoiser, noise, alpha)
        ].append(float(np.mean(values)))
    denoiser_noise_alpha_summary = []
    for key, values in sorted(denoiser_noise_alpha_by_split.items()):
        rec = dict(zip(('dataset', 'classifier', 'protocol', 'denoiser',
                        'noise', 'alpha'), key))
        rec.update(_stats(values))
        denoiser_noise_alpha_summary.append(rec)

    report = {
        'schema_version': 1,
        'result_root': str(a.result_root.resolve()),
        'included_manifests': len({r['manifest'] for r in rows}),
        'excluded_manifests': excluded,
        'rows': len(rows),
        'estimand': 'macro-F1 recovery = residual-alpha - noisy',
        'independence_policy': (
            'alpha selection averages cells within each dependent split first; '
            'split/subject-session is the analysis block'),
        'cell_descriptive_summary': summaries,
        'alpha_selection_split_blocked': alpha_selection,
        'screen_gate_definition': {
            'min_mean_recovery': a.screen_min_mean,
            'min_positive_split_fraction':
                a.screen_min_positive_fraction,
        },
        'screen_decision': winners,
        'noise_specific_alpha_summary': noise_alpha_summary,
        'artifact_specific_alpha_screen': artifact_specific,
        'denoiser_alpha_summary': denoiser_alpha_summary,
        'denoiser_noise_alpha_summary': denoiser_noise_alpha_summary,
    }
    (a.output_dir / 'summary.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({
        'included_manifests': report['included_manifests'],
        'excluded_manifests': len(excluded),
        'rows': len(rows),
        'alpha_selection_split_blocked': alpha_selection,
        'screen_decision': winners,
        'artifact_specific_alpha_screen': artifact_specific,
    }, indent=2))


if __name__ == '__main__':
    main()
