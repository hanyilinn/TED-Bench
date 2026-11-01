#!/usr/bin/env python3
"""Subject-level inference for fixed alpha=0.5 chanz+SimpleCNN v6."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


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


def mf1(cell):
    return float(cell['macro-f1'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-root', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--amendment', type=Path, required=True)
    p.add_argument('--evaluator', type=Path, required=True)
    p.add_argument('--v5-lock', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args(argv)
    protocol = json.loads(a.protocol.read_text(encoding='utf-8'))
    queue_path = a.experiment_root / 'queue.json'
    queue = json.loads(queue_path.read_text(encoding='utf-8'))
    if queue.get('status') != 'complete' or queue.get('failures'):
        raise RuntimeError('v6 queue not complete and clean')
    if queue.get('protocol_sha256') != sha256(a.protocol) or \
            queue.get('amendment_sha256') != sha256(a.amendment) or \
            queue.get('evaluator_sha256') != sha256(a.evaluator) or \
            queue.get('v5_lock_sha256') != sha256(a.v5_lock):
        raise RuntimeError('v6 queue hash mismatch')
    cfg = protocol['fixed_configuration']
    gate = protocol['inference']['success_gate']
    rows, records = [], []
    for part in cfg['parts']:
        path = a.experiment_root / 'results/dep' / f'dep_{part}' / \
            'manifest.json'
        m = json.loads(path.read_text(encoding='utf-8'))
        if m.get('status') != 'complete' or m.get('split') != part or \
                m.get('alpha') != 0.5 or m.get('feat_norm') != 'chanz' or \
                m.get('denoiser') != 'SimpleCNN':
            raise RuntimeError(f'v6 manifest scope mismatch {path}')
        if m.get('protocol_sha256') != sha256(a.protocol) or \
                m.get('amendment_sha256') != sha256(a.amendment) or \
                m.get('evaluator_sha256') != sha256(a.evaluator) or \
                m.get('v5_lock_sha256') != sha256(a.v5_lock):
            raise RuntimeError(f'v6 manifest hash mismatch {path}')
        keys = {f'{n}|{float(z):+.0f}dB' for n in cfg['artifacts']
                for z in cfg['snr_db']}
        if set(m['noisy_metric_exact_source']) != keys or \
                set(m['half_residual_metric']) != keys:
            raise RuntimeError(f'v6 cell coverage mismatch {path}')
        clean = mf1(m['clean_metric_exact_source'])
        deg, rec, full = [], [], []
        for key in sorted(keys):
            noisy = mf1(m['noisy_metric_exact_source'][key])
            half = mf1(m['half_residual_metric'][key])
            full_value = mf1(m['full_replacement_metric_exact_source'][key])
            deg.append(clean - noisy)
            rec.append(half - noisy)
            full.append(full_value - noisy)
        rows.append({'subject': part - 30, 'part': part, 'clean': clean,
                     'degradation': float(np.mean(deg)),
                     'half_recovery': float(np.mean(rec)),
                     'full_recovery_reference': float(np.mean(full))})
        records.append({'part': part, 'path': str(path),
                        'sha256': sha256(path)})
    clean = describe([x['clean'] for x in rows])
    degradation = describe([x['degradation'] for x in rows], infer=True)
    recovery = describe([x['half_recovery'] for x in rows], infer=True)
    full_reference = describe(
        [x['full_recovery_reference'] for x in rows], infer=True)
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
        'analysis': 'emotion_chanz_simplecnn_residual_v6',
        'created_at': datetime.now().astimezone().isoformat(),
        'claim_status': protocol['status'],
        'independent_unit': 'subject',
        'protocol_sha256': sha256(a.protocol),
        'amendment_sha256': sha256(a.amendment),
        'evaluator_sha256': sha256(a.evaluator),
        'v5_lock_sha256': sha256(a.v5_lock),
        'queue_sha256': sha256(queue_path),
        'manifests': records,
        'subject_rows': rows,
        'clean': clean,
        'degradation': degradation,
        'half_recovery': recovery,
        'full_replacement_reference': full_reference,
        'gate_checks': checks,
        'success': bool(all(checks.values())),
    }
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / 'summary.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({
        'clean': clean,
        'degradation': degradation,
        'half_recovery': recovery,
        'full_replacement_reference': full_reference,
        'gate_checks': checks,
        'success': report['success'],
    }, indent=2))


if __name__ == '__main__':
    main()
