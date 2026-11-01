#!/usr/bin/env python3
"""Audit and analyze the v5 session-3 subject-level stress test."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


NOISES = ['EOG', 'EMG', 'ECG', 'motion']
SNRS = [-5.0, 0.0, 5.0]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def metric(cell):
    return float(cell['macro-f1'])


def describe(values, infer=False):
    x = np.asarray(values, dtype=float)
    out = {'n': int(len(x)), 'mean': float(x.mean()),
           'median': float(np.median(x)),
           'positive_n': int((x > 0).sum()),
           'positive_fraction': float((x > 0).mean()),
           'values': [float(v) for v in x]}
    if infer:
        rng = np.random.default_rng(20260925)
        means = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        out['bootstrap_95ci'] = [float(v) for v in
                                 np.quantile(means, [0.025, 0.975])]
        out['wilcoxon_two_sided_p'] = float(wilcoxon(
            x, zero_method='wilcox', alternative='two-sided').pvalue)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-root', type=Path, required=True)
    p.add_argument('--lock', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--runner', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args(argv)
    lock = json.loads(a.lock.read_text(encoding='utf-8'))
    protocol = json.loads(a.protocol.read_text(encoding='utf-8'))
    queue_path = a.experiment_root / 'queue.json'
    queue = json.loads(queue_path.read_text(encoding='utf-8'))
    if queue.get('status') != 'complete' or queue.get('failures'):
        raise RuntimeError('queue is not complete and clean')
    if queue.get('lock_sha256') != sha256(a.lock) or \
            queue.get('protocol_sha256') != sha256(a.protocol):
        raise RuntimeError('queue hash mismatch')
    runner_hash = sha256(a.runner)
    if queue.get('runner_sha256') != runner_hash or \
            lock.get('private_runner_sha256') != runner_hash:
        raise RuntimeError('runner hash mismatch')
    gate = protocol['inference']['success_gate']
    rows, records = [], []
    for part in lock['parts']:
        path = a.experiment_root / 'results' / 'dep' / f'dep_{part}' / \
            'manifest.json'
        m = json.loads(path.read_text(encoding='utf-8'))
        if m.get('status') != 'complete' or m.get('feat_norm') != 'chanz' or \
                m.get('denoisers') != ['SimpleCNN'] or \
                m.get('classifiers') != ['GCBNet'] or \
                int(m.get('dep_part')) != part:
            raise RuntimeError(f'manifest scope mismatch {path}')
        if m.get('code_sha256', {}).get(
                'emotion_feature_norm_v3_private_runner') != runner_hash:
            raise RuntimeError(f'manifest runner mismatch {path}')
        cell = m['results']['GCBNet']['frozen_clean']
        expected = {'clean'} | {
            f'noisy_{n}_{z:+.0f}dB' for n in NOISES for z in SNRS} | {
            f'den_SimpleCNN_{n}_{z:+.0f}dB' for n in NOISES for z in SNRS}
        if set(cell) != expected:
            raise RuntimeError(f'cell coverage mismatch {path}')
        clean = metric(cell['clean'])
        deg, rec = [], []
        for noise in NOISES:
            for snr in SNRS:
                noisy = metric(cell[f'noisy_{noise}_{snr:+.0f}dB'])
                den = metric(cell[f'den_SimpleCNN_{noise}_{snr:+.0f}dB'])
                deg.append(clean - noisy)
                rec.append(den - noisy)
        rows.append({'subject': int(part - 30), 'part': int(part),
                     'clean': clean, 'degradation': float(np.mean(deg)),
                     'recovery': float(np.mean(rec))})
        records.append({'part': int(part), 'path': str(path),
                        'sha256': sha256(path)})
    clean = describe([r['clean'] for r in rows])
    degradation = describe([r['degradation'] for r in rows], infer=True)
    recovery = describe([r['recovery'] for r in rows], infer=True)
    checks = {
        'clean_mean': clean['mean'] >= gate['mean_clean_macro_f1_min'],
        'degradation_mean': degradation['mean'] >=
            gate['mean_degradation_macro_f1_min'],
        'degradation_ci_lower': degradation['bootstrap_95ci'][0] >
            gate['degradation_ci_lower_gt'],
        'degradation_positive_subjects': degradation['positive_n'] >=
            gate['positive_degradation_subjects_min'],
        'recovery_mean': recovery['mean'] >=
            gate['mean_recovery_macro_f1_min'],
        'recovery_ci_lower': recovery['bootstrap_95ci'][0] >
            gate['recovery_ci_lower_gt'],
        'recovery_wilcoxon': recovery['wilcoxon_two_sided_p'] <
            gate['recovery_wilcoxon_p_lt'],
        'recovery_positive_subjects': recovery['positive_n'] >=
            gate['positive_recovery_subjects_min'],
    }
    report = {
        'schema_version': 1,
        'analysis': 'emotion_chanz_simplecnn_v5_session3',
        'created_at': datetime.now().astimezone().isoformat(),
        'claim_status': protocol['status'],
        'independent_unit': 'subject',
        'lock_sha256': sha256(a.lock),
        'protocol_sha256': sha256(a.protocol),
        'runner_sha256': runner_hash,
        'queue_sha256': sha256(queue_path),
        'manifests': records,
        'subject_rows': rows,
        'clean': clean,
        'degradation': degradation,
        'recovery': recovery,
        'gate_checks': checks,
        'success': bool(all(checks.values())),
    }
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / 'summary.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in
                      ('clean', 'degradation', 'recovery',
                       'gate_checks', 'success')}, indent=2))


if __name__ == '__main__':
    main()
