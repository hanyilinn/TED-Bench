#!/usr/bin/env python3
"""Audit the corrected v3 screen and lock one normalization if it passes."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np


SPLITS = [2, 8, 17, 23]
NORMS = ['bandz', 'chanz', 'winz', 'zscore']
DENOISERS = ['EEGDnet', 'EEGIFNet', 'CT_DCENet', 'ResCNN', 'SimpleCNN']
NOISES = ['EOG', 'EMG', 'ECG', 'motion']
SNRS = [-5.0, 0.0, 5.0]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def metric(cell: dict) -> float:
    for key in ('macro-f1', 'macro_f1', 'macro F1'):
        if key in cell:
            return float(cell[key])
    raise KeyError(f'macro-F1 metric absent: {sorted(cell)}')


def describe(values):
    x = np.asarray(values, dtype=float)
    return {
        'n': int(x.size),
        'mean': float(x.mean()),
        'median': float(np.median(x)),
        'positive_fraction': float((x > 0).mean()),
        'values': [float(v) for v in x],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-root', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--amendment', type=Path, required=True)
    p.add_argument('--runner', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args(argv)

    protocol = json.loads(a.protocol.read_text(encoding='utf-8'))
    amendment = json.loads(a.amendment.read_text(encoding='utf-8'))
    if protocol.get('protocol_id') != 'emotion_feature_norm_v3_20260925':
        raise ValueError('unexpected protocol')
    if amendment.get('amendment_id') != \
            'emotion_feature_norm_v3_implementation_amendment_20260925':
        raise ValueError('unexpected amendment')
    gate = protocol['development']['gate']
    runner_hash = sha256(a.runner)

    manifests = {}
    records = []
    for norm in NORMS:
        for split in SPLITS:
            path = a.experiment_root / f'results_{norm}' / 'dep' / \
                f'dep_{split}' / 'manifest.json'
            if not path.exists():
                raise RuntimeError(f'missing manifest: {path}')
            m = json.loads(path.read_text(encoding='utf-8'))
            if m.get('status') != 'complete':
                raise RuntimeError(f'incomplete manifest: {path}')
            if m.get('pipeline_revision') != \
                    'emotion_artifact_v1_feature_norm_v3':
                raise RuntimeError(f'wrong pipeline revision: {path}')
            if m.get('feat_norm') != norm:
                raise RuntimeError(f'normalization mismatch: {path}')
            if m.get('dataset') != 'seed' or m.get('paradigm') != 'dep':
                raise RuntimeError(f'dataset/paradigm mismatch: {path}')
            if int(m.get('dep_part')) != split:
                raise RuntimeError(f'split mismatch: {path}')
            if m.get('protocols_run') != 'frozen_only':
                raise RuntimeError(f'protocol scope mismatch: {path}')
            if m.get('classifiers') != ['GCBNet']:
                raise RuntimeError(f'classifier mismatch: {path}')
            if m.get('denoisers') != DENOISERS:
                raise RuntimeError(f'denoiser mismatch: {path}')
            if m.get('noise_types') != NOISES or \
                    [float(x) for x in m.get('snr_levels', [])] != SNRS:
                raise RuntimeError(f'condition grid mismatch: {path}')
            got_hash = m.get('code_sha256', {}).get(
                'emotion_feature_norm_v3_private_runner')
            if got_hash != runner_hash:
                raise RuntimeError(f'private runner hash mismatch: {path}')
            cell = m.get('results', {}).get('GCBNet', {}).get('frozen_clean')
            if not isinstance(cell, dict):
                raise RuntimeError(f'missing frozen-clean results: {path}')
            expected_keys = {'clean'}
            expected_keys |= {
                f'noisy_{noise}_{snr:+.0f}dB'
                for noise in NOISES for snr in SNRS
            }
            expected_keys |= {
                f'den_{den}_{noise}_{snr:+.0f}dB'
                for den in DENOISERS for noise in NOISES for snr in SNRS
            }
            if set(cell) != expected_keys:
                raise RuntimeError(
                    f'cell coverage mismatch {path}: '
                    f'missing={sorted(expected_keys-set(cell))} '
                    f'extra={sorted(set(cell)-expected_keys)}')
            manifests[(norm, split)] = cell
            records.append({'norm': norm, 'split': split,
                            'path': str(path), 'sha256': sha256(path)})

    summaries = []
    for norm in NORMS:
        split_clean, split_deg, split_rec = [], [], []
        denoiser_split = {den: [] for den in DENOISERS}
        for split in SPLITS:
            cell = manifests[(norm, split)]
            clean = metric(cell['clean'])
            deg, rec = [], []
            by_den = {den: [] for den in DENOISERS}
            for noise in NOISES:
                for snr in SNRS:
                    noisy = metric(cell[f'noisy_{noise}_{snr:+.0f}dB'])
                    deg.append(clean - noisy)
                    for den in DENOISERS:
                        den_value = metric(
                            cell[f'den_{den}_{noise}_{snr:+.0f}dB'])
                        value = den_value - noisy
                        rec.append(value)
                        by_den[den].append(value)
            split_clean.append(clean)
            split_deg.append(float(np.mean(deg)))
            split_rec.append(float(np.mean(rec)))
            for den in DENOISERS:
                denoiser_split[den].append(float(np.mean(by_den[den])))

        clean_s = describe(split_clean)
        deg_s = describe(split_deg)
        rec_s = describe(split_rec)
        by_den_s = {den: describe(vals)
                    for den, vals in denoiser_split.items()}
        n_positive_den = sum(x['mean'] > 0 for x in by_den_s.values())
        checks = {
            'clean_mean': clean_s['mean'] >= gate['mean_clean_macro_f1_min'],
            'degradation_mean':
                deg_s['mean'] >= gate['mean_degradation_macro_f1_min'],
            'degradation_positive_split_fraction':
                deg_s['positive_fraction'] >=
                gate['positive_degradation_split_fraction_min'],
            'recovery_mean':
                rec_s['mean'] >= gate['mean_recovery_macro_f1_min'],
            'recovery_positive_split_fraction':
                rec_s['positive_fraction'] >=
                gate['positive_recovery_split_fraction_min'],
            'positive_denoiser_count':
                n_positive_den >= gate['denoisers_with_positive_mean_recovery_min'],
        }
        summaries.append({
            'normalization': norm,
            'clean': clean_s,
            'degradation': deg_s,
            'recovery': rec_s,
            'recovery_by_denoiser': by_den_s,
            'denoisers_with_positive_mean_recovery': int(n_positive_den),
            'gate_checks': checks,
            'gate_pass': bool(all(checks.values())),
        })

    passing = [x for x in summaries if x['gate_pass']]
    order = {name: i for i, name in enumerate(NORMS)}
    selected = (max(passing, key=lambda x: (
        x['recovery']['mean'], -order[x['normalization']]))
                if passing else None)

    a.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = a.output_dir / 'development_summary.json'
    report = {
        'schema_version': 1,
        'analysis': 'emotion_feature_norm_v3_corrected_development_gate',
        'created_at': datetime.now().astimezone().isoformat(),
        'protocol': str(a.protocol.resolve()),
        'protocol_sha256': sha256(a.protocol),
        'implementation_amendment': str(a.amendment.resolve()),
        'implementation_amendment_sha256': sha256(a.amendment),
        'private_runner': str(a.runner.resolve()),
        'private_runner_sha256': runner_hash,
        'independence_policy':
            'average artifact/SNR/denoiser cells within each split first',
        'manifests': records,
        'normalizations': summaries,
        'gate_pass': bool(selected),
        'selected_normalization': (
            selected['normalization'] if selected else None),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')

    if selected:
        lock = {
            'schema_version': 1,
            'branch_id': 'emotion_feature_norm_v3_gcbnet',
            'status': 'locked_before_expansion',
            'locked_at': datetime.now().astimezone().isoformat(),
            'dataset': 'seed',
            'classifier': 'GCBNet',
            'training_protocol': 'frozen_clean',
            'normalization': selected['normalization'],
            'denoisers': DENOISERS,
            'artifacts': NOISES,
            'snr_db': SNRS,
            'development_splits': SPLITS,
            'expansion_splits': [x for x in range(1, 31)
                                 if x not in SPLITS],
            'protocol_sha256': sha256(a.protocol),
            'implementation_amendment_sha256': sha256(a.amendment),
            'private_runner_sha256': runner_hash,
            'development_report_sha256': sha256(report_path),
            'selection': 'maximum mean recovery among candidates passing every gate',
        }
        (a.output_dir / 'locked_norm_rule.json').write_text(
            json.dumps(lock, indent=2), encoding='utf-8')

    print(json.dumps({
        'gate_pass': bool(selected),
        'selected_normalization': (
            selected['normalization'] if selected else None),
        'summary': [{
            'normalization': x['normalization'],
            'clean': x['clean']['mean'],
            'degradation': x['degradation']['mean'],
            'recovery': x['recovery']['mean'],
            'positive_recovery_splits': x['recovery']['positive_fraction'],
            'positive_denoisers': x['denoisers_with_positive_mean_recovery'],
            'pass': x['gate_pass'],
        } for x in summaries],
    }, indent=2))


if __name__ == '__main__':
    main()
