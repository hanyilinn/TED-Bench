#!/usr/bin/env python3
"""Subject-level inference for the locked v3 normalization expansion."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


DENOISERS = ['EEGDnet', 'EEGIFNet', 'CT_DCENet', 'ResCNN', 'SimpleCNN']
NOISES = ['EOG', 'EMG', 'ECG', 'motion']
SNRS = [-5.0, 0.0, 5.0]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def metric(cell):
    for key in ('macro-f1', 'macro_f1', 'macro F1'):
        if key in cell:
            return float(cell[key])
    raise KeyError(f'macro-F1 metric absent: {sorted(cell)}')


def bootstrap_ci(values, seed=20260925, reps=10000):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(reps, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def describe(values, *, infer=False):
    x = np.asarray(values, dtype=float)
    out = {
        'n': int(len(x)),
        'mean': float(x.mean()),
        'median': float(np.median(x)),
        'positive_n': int((x > 0).sum()),
        'positive_fraction': float((x > 0).mean()),
        'values': [float(v) for v in x],
    }
    if infer:
        out['bootstrap_95ci'] = bootstrap_ci(x)
        try:
            out['wilcoxon_two_sided_p'] = float(wilcoxon(
                x, zero_method='wilcox', alternative='two-sided').pvalue)
        except ValueError:
            out['wilcoxon_two_sided_p'] = 1.0
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-root', type=Path, required=True)
    p.add_argument('--lock', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--runner', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args(argv)
    lock = json.loads(a.lock.read_text(encoding='utf-8'))
    plan = json.loads(a.plan.read_text(encoding='utf-8'))
    classifier = lock.get('classifier', 'GCBNet')
    suffix = classifier.lower()
    # The GCBNet primary started with the original unsuffixed v4 path.  The
    # predeclared conditional DGCNN transfer uses suffixed paths so results can
    # never overwrite the primary branch.
    queue_path = (a.experiment_root / 'expansion_queue.json'
                  if classifier == 'GCBNet' else
                  a.experiment_root / f'expansion_queue_{suffix}.json')
    queue = json.loads(queue_path.read_text(encoding='utf-8'))
    if queue.get('status') != 'complete' or queue.get('failures'):
        raise RuntimeError('expansion queue is not complete and clean')
    if queue.get('lock_sha256') != sha256(a.lock):
        raise RuntimeError('expansion queue lock hash mismatch')
    if queue.get('plan_sha256') != sha256(a.plan):
        raise RuntimeError('expansion queue plan hash mismatch')
    runner_hash = sha256(a.runner)
    if lock.get('private_runner_sha256') != runner_hash or \
            queue.get('runner_sha256') != runner_hash:
        raise RuntimeError('private runner hash mismatch')
    norm = lock['normalization']
    parts = [int(x) for x in plan['holdout']['parts']]
    gate = plan['inference']['success_gate']

    part_values = {}
    manifest_records = []
    for part in parts:
        result_name = (f'expansion_results_{norm}'
                       if classifier == 'GCBNet' else
                       f'expansion_results_{norm}_{suffix}')
        path = a.experiment_root / result_name / 'dep' / f'dep_{part}' / \
            'manifest.json'
        if not path.exists():
            raise RuntimeError(f'missing manifest {path}')
        m = json.loads(path.read_text(encoding='utf-8'))
        if m.get('status') != 'complete' or m.get('feat_norm') != norm:
            raise RuntimeError(f'incomplete/wrong-normalization manifest {path}')
        if m.get('pipeline_revision') != \
                'emotion_artifact_v1_feature_norm_v3':
            raise RuntimeError(f'wrong pipeline revision {path}')
        if int(m.get('dep_part')) != part or \
                m.get('protocols_run') != 'frozen_only':
            raise RuntimeError(f'part/scope mismatch {path}')
        if m.get('code_sha256', {}).get(
                'emotion_feature_norm_v3_private_runner') != runner_hash:
            raise RuntimeError(f'runner hash mismatch {path}')
        if m.get('classifiers') != [classifier]:
            raise RuntimeError(f'classifier mismatch {path}')
        cell = m['results'][classifier]['frozen_clean']
        expected = {'clean'}
        expected |= {f'noisy_{n}_{z:+.0f}dB' for n in NOISES for z in SNRS}
        expected |= {f'den_{d}_{n}_{z:+.0f}dB' for d in DENOISERS
                     for n in NOISES for z in SNRS}
        if set(cell) != expected:
            raise RuntimeError(f'condition coverage mismatch {path}')
        clean = metric(cell['clean'])
        deg, rec = [], []
        den_rec = {den: [] for den in DENOISERS}
        for noise in NOISES:
            for snr in SNRS:
                noisy = metric(cell[f'noisy_{noise}_{snr:+.0f}dB'])
                deg.append(clean - noisy)
                for den in DENOISERS:
                    value = metric(
                        cell[f'den_{den}_{noise}_{snr:+.0f}dB']) - noisy
                    rec.append(value)
                    den_rec[den].append(value)
        part_values[part] = {
            'clean': clean,
            'degradation': float(np.mean(deg)),
            'recovery': float(np.mean(rec)),
            'by_denoiser': {den: float(np.mean(x))
                            for den, x in den_rec.items()},
        }
        manifest_records.append({'part': part, 'path': str(path),
                                 'sha256': sha256(path)})

    subject_rows = []
    for subject in plan['holdout']['subjects']:
        subject = int(subject)
        subject_parts = [subject, subject + 15]
        if not all(x in part_values for x in subject_parts):
            raise RuntimeError(f'missing session pair for subject {subject}')
        row = {
            'subject': subject,
            'parts': subject_parts,
            'clean': float(np.mean([part_values[x]['clean']
                                    for x in subject_parts])),
            'degradation': float(np.mean([part_values[x]['degradation']
                                          for x in subject_parts])),
            'recovery': float(np.mean([part_values[x]['recovery']
                                       for x in subject_parts])),
            'by_denoiser': {
                den: float(np.mean([part_values[x]['by_denoiser'][den]
                                    for x in subject_parts]))
                for den in DENOISERS
            },
        }
        subject_rows.append(row)
    if len(subject_rows) != 13:
        raise RuntimeError(f'expected 13 independent subjects, got {len(subject_rows)}')

    clean = describe([r['clean'] for r in subject_rows])
    degradation = describe([r['degradation'] for r in subject_rows], infer=True)
    recovery = describe([r['recovery'] for r in subject_rows], infer=True)
    by_denoiser = {
        den: describe([r['by_denoiser'][den] for r in subject_rows], infer=True)
        for den in DENOISERS
    }
    positive_den = sum(x['mean'] > 0 for x in by_denoiser.values())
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
        'positive_denoiser_count': positive_den >=
            gate['denoisers_with_positive_mean_recovery_min'],
    }
    success = bool(all(checks.values()))
    report = {
        'schema_version': 1,
        'analysis': 'emotion_feature_norm_v3_subject_holdout_expansion',
        'created_at': datetime.now().astimezone().isoformat(),
        'normalization': norm,
        'classifier': classifier,
        'independent_unit': 'subject (two sessions averaged first)',
        'lock_sha256': sha256(a.lock),
        'plan_sha256': sha256(a.plan),
        'private_runner_sha256': runner_hash,
        'expansion_queue_sha256': sha256(queue_path),
        'manifests': manifest_records,
        'subject_rows': subject_rows,
        'clean': clean,
        'degradation': degradation,
        'recovery': recovery,
        'recovery_by_denoiser': by_denoiser,
        'denoisers_with_positive_mean_recovery': int(positive_den),
        'gate_checks': checks,
        'success': success,
    }
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / 'expansion_summary.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({
        'normalization': norm,
        'classifier': classifier,
        'clean_mean': clean['mean'],
        'degradation': degradation,
        'recovery': recovery,
        'positive_denoisers': positive_den,
        'gate_checks': checks,
        'success': success,
    }, indent=2))


if __name__ == '__main__':
    main()
