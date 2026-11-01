#!/usr/bin/env python3
"""Analyze a locked emotion confirmation rule at the subject level.

The confirmation session has one dependent split per SEED subject.  All
artifact/SNR/denoiser cells are averaged *within* subject before uncertainty or
hypothesis tests are computed, so windows and conditions are never treated as
independent replicates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _stats(values):
    x = np.asarray(values, dtype=float)
    return {
        'n': int(x.size),
        'mean': float(x.mean()) if x.size else None,
        'median': float(np.median(x)) if x.size else None,
        'sd': float(x.std(ddof=1)) if x.size > 1 else None,
        'positive_fraction': float((x > 0).mean()) if x.size else None,
        'zero_fraction': float((x == 0).mean()) if x.size else None,
    }


def _bootstrap_mean_ci(values, seed=20260925, reps=10000):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(reps, dtype=float)
    for i in range(reps):
        means[i] = rng.choice(x, size=x.size, replace=True).mean()
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def _rank_biserial_onesample(values):
    x = np.asarray(values, dtype=float)
    nz = x[x != 0]
    if nz.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nz), method='average')
    pos = float(ranks[nz > 0].sum())
    neg = float(ranks[nz < 0].sum())
    return (pos - neg) / (pos + neg)


def _subject_inference(values):
    x = np.asarray(values, dtype=float)
    out = _stats(x)
    out['bootstrap_mean_ci95'] = _bootstrap_mean_ci(x)
    if x.size >= 3:
        sh = stats.shapiro(x)
        out['shapiro_w'] = float(sh.statistic)
        out['shapiro_p'] = float(sh.pvalue)
    else:
        out['shapiro_w'] = out['shapiro_p'] = None
    if np.any(x != 0):
        wt = stats.wilcoxon(x, zero_method='wilcox', alternative='two-sided',
                            method='auto')
        out['wilcoxon_w'] = float(wt.statistic)
        out['wilcoxon_p_two_sided'] = float(wt.pvalue)
        out['rank_biserial'] = float(_rank_biserial_onesample(x))
        nonzero = x[x != 0]
        bt = stats.binomtest(int((nonzero > 0).sum()), int(nonzero.size),
                             p=0.5, alternative='two-sided')
        out['sign_test_positive'] = int((nonzero > 0).sum())
        out['sign_test_nonzero_n'] = int(nonzero.size)
        out['sign_test_p_two_sided'] = float(bt.pvalue)
    else:
        out.update({'wilcoxon_w': 0.0, 'wilcoxon_p_two_sided': 1.0,
                    'rank_biserial': 0.0, 'sign_test_positive': 0,
                    'sign_test_nonzero_n': 0,
                    'sign_test_p_two_sided': 1.0})
    return out


def _bh_adjust(records, p_key='wilcoxon_p_two_sided'):
    """Benjamini-Hochberg correction within one reported stratum family."""
    if not records:
        return records
    pvals = np.asarray([float(x[p_key]) for x in records], dtype=float)
    order = np.argsort(pvals)
    adjusted = np.empty_like(pvals)
    running = 1.0
    m = len(pvals)
    for rank0 in range(m - 1, -1, -1):
        idx = order[rank0]
        rank = rank0 + 1
        running = min(running, pvals[idx] * m / rank)
        adjusted[idx] = running
    for rec, value in zip(records, adjusted):
        rec[p_key + '_bh'] = float(min(value, 1.0))
    return records


def _alpha_metric(by_alpha, target):
    for label, metric in by_alpha.items():
        if abs(float(label) - float(target)) < 1e-12:
            return metric
    raise KeyError(f'locked alpha {target} absent; available={list(by_alpha)}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result-root', type=Path, required=True)
    p.add_argument('--rule', type=Path, required=True,
                   help='JSON with branch_id, classifier, protocol, and either alpha or alpha_by_noise')
    p.add_argument('--amendment', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--expected-splits', type=int, nargs='+', required=True)
    p.add_argument('--expected-denoisers', nargs='+', required=True)
    p.add_argument('--expected-noises', nargs='+', required=True)
    p.add_argument('--expected-snr', type=float, nargs='+', required=True)
    a = p.parse_args(argv)

    rule = json.loads(a.rule.read_text(encoding='utf-8'))
    amendment = json.loads(a.amendment.read_text(encoding='utf-8'))
    if amendment.get('amendment_id') != 'emotion_parity_v2_endpoint_exact_20260925':
        raise ValueError('unexpected endpoint amendment')
    amendment_sha256 = _sha256(a.amendment)
    if rule.get('amendment_sha256') != amendment_sha256:
        raise ValueError('rule/amendment hash mismatch')
    if ('alpha' in rule) == ('alpha_by_noise' in rule):
        raise ValueError('rule must contain exactly one of alpha or alpha_by_noise')
    expected_splits = set(a.expected_splits)
    expected_denoisers = set(a.expected_denoisers)
    expected_noises = set(a.expected_noises)
    expected_snr = {float(x) for x in a.expected_snr}

    rows = []
    seen = set()
    manifests = []
    for path in sorted(a.result_root.rglob('manifest.json')):
        m = json.loads(path.read_text(encoding='utf-8'))
        if (m.get('classifier') != rule['classifier']
                or m.get('protocol') != rule['protocol']):
            continue
        if m.get('status') != 'complete' or not m.get('audit_pass'):
            raise RuntimeError(f'incomplete or failed audit: {path}')
        if m.get('pipeline_revision') != 'emotion_residual_alpha_v2_endpoint_exact':
            raise RuntimeError(f'wrong pipeline revision: {path}')
        if m.get('amendment_sha256') != amendment_sha256:
            raise RuntimeError(f'manifest/amendment hash mismatch: {path}')
        split = int(m['split'])
        if split not in expected_splits:
            continue
        manifests.append(str(path))
        clean = float(m['clean_current_metric']['macro-f1'])
        for cell_id, by_alpha in m['results'].items():
            denoiser, noise, snr_label = cell_id.split('|')
            snr = float(snr_label[:-2])
            if (denoiser not in expected_denoisers or noise not in expected_noises
                    or snr not in expected_snr):
                continue
            key = (split, denoiser, noise, snr)
            if key in seen:
                raise RuntimeError(f'duplicate confirmation cell: {key}')
            seen.add(key)
            alpha = (float(rule['alpha']) if 'alpha' in rule
                     else float(rule['alpha_by_noise'][noise]))
            noisy = float(_alpha_metric(by_alpha, 0.0)['macro-f1'])
            selected = float(_alpha_metric(by_alpha, alpha)['macro-f1'])
            degradation = clean - noisy
            recovery = selected - noisy
            rows.append({
                'branch_id': rule['branch_id'], 'split': split,
                'subject0': int(m['subject0']), 'session0': int(m['session0']),
                'classifier': m['classifier'], 'protocol': m['protocol'],
                'denoiser': denoiser, 'noise': noise, 'snr': snr,
                'locked_alpha': alpha, 'clean_macro_f1': clean,
                'noisy_macro_f1': noisy, 'selected_macro_f1': selected,
                'degradation': degradation, 'recovery': recovery,
                'cgr': recovery / degradation if degradation > 0 else None,
                'manifest': str(path),
            })

    expected_keys = {(s, d, n, z) for s in expected_splits
                     for d in expected_denoisers for n in expected_noises
                     for z in expected_snr}
    missing = sorted(expected_keys - seen)
    extra = sorted(seen - expected_keys)
    if missing or extra:
        raise RuntimeError(f'cell coverage mismatch missing={missing[:5]} ({len(missing)}) '
                           f'extra={extra[:5]} ({len(extra)})')

    a.output_dir.mkdir(parents=True, exist_ok=True)
    with (a.output_dir / 'cell_results.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    split_groups = defaultdict(list)
    for row in rows:
        split_groups[row['split']].append(row)
    split_rows = []
    for split, values in sorted(split_groups.items()):
        split_rows.append({
            'split': split, 'subject0': values[0]['subject0'],
            'session0': values[0]['session0'], 'cells': len(values),
            'mean_degradation': float(np.mean([x['degradation'] for x in values])),
            'mean_recovery': float(np.mean([x['recovery'] for x in values])),
            'mean_cgr_valid': (float(np.mean([x['cgr'] for x in values if x['cgr'] is not None]))
                               if any(x['cgr'] is not None for x in values) else None),
        })
    with (a.output_dir / 'subject_results.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(split_rows[0]))
        w.writeheader(); w.writerows(split_rows)

    def stratified(field):
        groups = defaultdict(lambda: defaultdict(list))
        for row in rows:
            groups[row[field]][row['split']].append(row['recovery'])
        out = []
        for level, by_split in sorted(groups.items(), key=lambda x: str(x[0])):
            values = [float(np.mean(v)) for _, v in sorted(by_split.items())]
            rec = {field: level}; rec.update(_subject_inference(values)); out.append(rec)
        return _bh_adjust(out)

    subject_recovery = [x['mean_recovery'] for x in split_rows]
    subject_degradation = [x['mean_degradation'] for x in split_rows]
    report = {
        'schema_version': 1,
        'analysis': 'locked_confirmation_subject_level_v1',
        'rule': rule,
        'amendment': str(a.amendment.resolve()),
        'amendment_sha256': amendment_sha256,
        'result_root': str(a.result_root.resolve()),
        'manifests': sorted(manifests),
        'expected_splits': sorted(expected_splits),
        'cells': len(rows),
        'independence_policy': 'average all cells within subject before inference',
        'primary_estimand': 'macro-F1(selected locked rule) - macro-F1(noisy)',
        'subject_level_recovery': _subject_inference(subject_recovery),
        'subject_level_degradation': _subject_inference(subject_degradation),
        'by_denoiser_subject_blocked': stratified('denoiser'),
        'by_artifact_subject_blocked': stratified('noise'),
        'by_snr_subject_blocked': stratified('snr'),
    }
    (a.output_dir / 'summary.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
