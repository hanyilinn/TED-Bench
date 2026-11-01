#!/usr/bin/env python3
"""Audit the complete v2 development grid and lock a global alpha once."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


DEV_SPLITS = [2, 8, 17, 23]
CLASSIFIERS = ['GCBNet', 'DGCNN']
DENOISERS = ['EEGDnet', 'EEGIFNet', 'CT_DCENet', 'ResCNN', 'SimpleCNN']
NOISES = ['EOG', 'EMG', 'ECG', 'motion']
SNRS = [-5.0, 0.0, 5.0]
ALPHAS = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def stats(x):
    x = np.asarray(x, dtype=float)
    return {'n': int(x.size), 'mean': float(x.mean()),
            'median': float(np.median(x)),
            'positive_fraction': float((x > 0).mean()),
            'values': [float(v) for v in x]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result-root', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--amendment', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args(argv)
    protocol = json.loads(a.protocol.read_text(encoding='utf-8'))
    amendment = json.loads(a.amendment.read_text(encoding='utf-8'))
    if amendment.get('amendment_id') != 'emotion_parity_v2_endpoint_exact_20260925':
        raise ValueError('unexpected endpoint amendment')
    gate = protocol['development']['gate']

    manifests = {}
    for path in sorted(a.result_root.rglob('manifest.json')):
        m = json.loads(path.read_text(encoding='utf-8'))
        key = (int(m['split']), m['classifier'], m['denoisers'][0])
        if key in manifests:
            raise RuntimeError(f'duplicate manifest {key}')
        manifests[key] = (path, m)
    expected = {(s, c, d) for s in DEV_SPLITS for c in CLASSIFIERS
                for d in DENOISERS}
    if set(manifests) != expected:
        raise RuntimeError(f'coverage mismatch missing={sorted(expected-set(manifests))} '
                           f'extra={sorted(set(manifests)-expected)}')

    rows = []
    manifest_records = []
    for key in sorted(expected):
        path, m = manifests[key]
        if m.get('status') != 'complete' or not m.get('audit_pass'):
            raise RuntimeError(f'incomplete/audit failure {path}')
        if m.get('pipeline_revision') != 'emotion_residual_alpha_v2_endpoint_exact':
            raise RuntimeError(f'wrong pipeline revision {path}')
        if m.get('amendment_sha256') != sha256(a.amendment):
            raise RuntimeError(f'amendment hash mismatch {path}')
        if m.get('protocol') != 'denoiser_aware':
            raise RuntimeError(f'wrong protocol {path}')
        expected_cells = {(d, n, z) for d in [key[2]] for n in NOISES
                          for z in SNRS}
        seen_cells = set()
        clean = float(m['clean_current_metric']['macro-f1'])
        for cell_id, by_alpha in m['results'].items():
            denoiser, noise, snr_label = cell_id.split('|')
            snr = float(snr_label[:-2])
            seen_cells.add((denoiser, noise, snr))
            found_alphas = sorted(float(x) for x in by_alpha)
            if len(found_alphas) != len(ALPHAS) or any(
                    not close(x, y) for x, y in zip(found_alphas, ALPHAS)):
                raise RuntimeError(f'alpha coverage mismatch {path} {cell_id}')
            noisy = float(next(v for k, v in by_alpha.items()
                               if close(k, 0.0))['macro-f1'])
            for alpha_key, metric in by_alpha.items():
                alpha = float(alpha_key)
                value = float(metric['macro-f1'])
                rows.append({'split': key[0], 'classifier': key[1],
                             'denoiser': denoiser, 'noise': noise,
                             'snr': snr, 'alpha': alpha,
                             'degradation': clean-noisy,
                             'recovery': value-noisy})
        if seen_cells != expected_cells:
            raise RuntimeError(f'cell coverage mismatch {path}')
        manifest_records.append({'path': str(path), 'sha256': sha256(path),
                                 'key': list(key)})

    summary = {}
    for classifier in CLASSIFIERS:
        alpha_records = []
        for alpha in ALPHAS[1:]:
            split_recovery, split_degradation = [], []
            for split in DEV_SPLITS:
                subset = [r for r in rows if r['classifier'] == classifier
                          and r['split'] == split and close(r['alpha'], alpha)]
                split_recovery.append(float(np.mean([r['recovery'] for r in subset])))
                split_degradation.append(float(np.mean([r['degradation'] for r in subset])))
            rs, ds = stats(split_recovery), stats(split_degradation)
            passed = (rs['mean'] >= gate['mean_recovery_macro_f1_min']
                      and rs['positive_fraction'] >= gate['positive_recovery_split_fraction_min']
                      and ds['mean'] >= gate['mean_degradation_macro_f1_min']
                      and ds['positive_fraction'] >= gate['positive_degradation_split_fraction_min'])
            by_denoiser = {}
            for denoiser in DENOISERS:
                values = []
                for split in DEV_SPLITS:
                    subset = [r for r in rows if r['classifier'] == classifier
                              and r['denoiser'] == denoiser
                              and r['split'] == split and close(r['alpha'], alpha)]
                    values.append(float(np.mean([r['recovery'] for r in subset])))
                by_denoiser[denoiser] = stats(values)
            alpha_records.append({'alpha': alpha, 'recovery': rs,
                                  'degradation': ds,
                                  'denoiser_blocked_recovery': by_denoiser,
                                  'screen_pass': bool(passed)})
        candidates = [x for x in alpha_records if x['screen_pass']]
        selected = (max(candidates, key=lambda x: (x['recovery']['mean'],
                                                    -x['alpha']))
                    if candidates else None)
        summary[classifier] = {'alpha_records': alpha_records,
                               'gate_pass': bool(selected),
                               'selected_alpha': (selected['alpha']
                                                  if selected else None)}

    a.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        'schema_version': 1,
        'analysis': 'emotion_parity_v2_complete_development_gate',
        'created_at': datetime.now().astimezone().isoformat(),
        'protocol': str(a.protocol.resolve()),
        'protocol_sha256': sha256(a.protocol),
        'amendment': str(a.amendment.resolve()),
        'amendment_sha256': sha256(a.amendment),
        'result_root': str(a.result_root.resolve()),
        'manifests': manifest_records,
        'independence_policy': 'average all cells within split before selection',
        'summary': summary,
    }
    (a.output_dir / 'development_summary.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')

    primary = summary['GCBNet']
    if primary['gate_pass']:
        common = {
            'schema_version': 1,
            'dataset': 'seed',
            'protocol': 'denoiser_aware',
            'alpha': primary['selected_alpha'],
            'denoisers': DENOISERS,
            'artifacts': NOISES,
            'snr_db': SNRS,
            'development_splits': DEV_SPLITS,
            'confirmation_splits': list(range(31, 46)),
            'protocol_sha256': sha256(a.protocol),
            'amendment_sha256': sha256(a.amendment),
            'development_report_sha256': sha256(
                a.output_dir / 'development_summary.json'),
            'locked_at': datetime.now().astimezone().isoformat(),
            'status': 'locked_before_confirmation',
        }
        primary_rule = dict(common, branch_id='emotion_parity_v2_gcbnet_primary',
                            classifier='GCBNet', selection='development selected')
        transfer_rule = dict(common, branch_id='emotion_parity_v2_dgcnn_transfer',
                             classifier='DGCNN',
                             selection='alpha transferred from GCBNet without retuning')
        (a.output_dir / 'locked_rule_gcbnet.json').write_text(
            json.dumps(primary_rule, indent=2), encoding='utf-8')
        (a.output_dir / 'locked_rule_dgcnn_transfer.json').write_text(
            json.dumps(transfer_rule, indent=2), encoding='utf-8')
    print(json.dumps({'GCBNet': summary['GCBNet']['selected_alpha'],
                      'GCBNet_pass': summary['GCBNet']['gate_pass'],
                      'DGCNN_dev_best': summary['DGCNN']['selected_alpha'],
                      'DGCNN_dev_pass': summary['DGCNN']['gate_pass']}, indent=2))


if __name__ == '__main__':
    main()
