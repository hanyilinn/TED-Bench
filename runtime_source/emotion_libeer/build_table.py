#!/usr/bin/env python3
"""Build canonical emotion-recognition baseline tables (SEED DE-LDS, LibEER
DGCNN / GCBNet) from the run_baseline.py summary shards.

Writes into paper_baselines/emotion/:
  * final_baseline_table.csv   — paper-facing, canonical seed-2024 runs
  * indep_multi_seed.csv       — subject-independent across the subject splits
                                 we ran (seed-2024/2025/2026), mean +/- std
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULT_ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise/results_emotion_libeer')
OUT_DIR = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise/paper_baselines/emotion')

# canonical (seed 2024) shards:  {model_paradigm: [shard summaries]}
SEED2024 = {
    'DGCNN_dep':  ['DGCNN_dep_s1', 'DGCNN_dep_s2', 'DGCNN_dep_s3'],
    'GCBNet_dep': ['GCBNet_dep_s1', 'GCBNet_dep_s2', 'GCBNet_dep_s3'],
    'DGCNN_indep': ['DGCNN_indep'],
    'GCBNet_indep': ['GCBNet_indep'],
}
# subject-independent subject-split seeds (robustness / distribution bounding)
INDEP_SEEDS = [str(s) for s in range(2025, 2033)]


def load_shard(name: str) -> dict:
    return json.loads((RESULT_ROOT / name / 'summary.json').read_text())


def dep_agg(shard_names):
    """mean / sample-std (np.std, ddof=0) over the 45 part accuracies."""
    parts = []
    for nm in shard_names:
        s = load_shard(nm)
        for pid, m in zip(s['part_ids'], s['per_round']):
            parts.append((pid, m))
    parts.sort()
    out = {}
    for metric in ('acc', 'macro-f1'):
        v = np.array([m[metric] for _, m in parts])
        out[metric] = (float(v.mean()), float(v.std()))
    return out, len(parts)


def indep_one(shard_name):
    s = load_shard(shard_name)
    m = s['per_round'][0]
    return s['seed'], m


def indep_agg(canonical_name, extra_names):
    """mean / sample-std across available subject-split seeds."""
    names = [canonical_name] + [n for n in extra_names
                                if (RESULT_ROOT / n / 'summary.json').exists()]
    runs = [indep_one(n) for n in names]
    out = {}
    for metric in ('acc', 'macro-f1'):
        v = np.array([m[metric] for _, m in runs])
        out[metric] = (float(v.mean()), float(v.std()) if len(v) > 1 else None)
    return out, len(runs)


def pct(x):
    return None if x is None else round(100.0 * x, 2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- canonical table ----
    # dep:    mean +/- sample-std over the 45 (session x subject) parts, seed 2024.
    # indep:  mean +/- sample-std over the subject splits (seeds 2024/2025/2026),
    #         matching LibEER result_log's mean-over-rounds statistic.
    rows = []
    for model in ('DGCNN', 'GCBNet'):
        # subject-dependent (canonical deterministic seed-2024)
        met, n = dep_agg(SEED2024[f'{model}_dep'])
        rows.append({
            'dataset': 'SEED (DE-LDS)', 'paradigm': 'subject-dependent',
            'model': model, 'n': n,
            'acc_mean_pct': pct(met['acc'][0]), 'acc_std_pct': pct(met['acc'][1]),
            'macro_f1_mean_pct': pct(met['macro-f1'][0]),
            'macro_f1_std_pct': pct(met['macro-f1'][1]),
            'seed': '2024 (all 45 parts)',
            'source': 'results_emotion_libeer',
        })
        # subject-independent (pool the subject splits we ran)
        met2, n2 = indep_agg(SEED2024[f'{model}_indep'][0],
                             [f'{model}_indep_s{s}' for s in INDEP_SEEDS])
        rows.append({
            'dataset': 'SEED (DE-LDS)', 'paradigm': 'subject-independent',
            'model': model, 'n': n2,
            'acc_mean_pct': pct(met2['acc'][0]), 'acc_std_pct': pct(met2['acc'][1]),
            'macro_f1_mean_pct': pct(met2['macro-f1'][0]),
            'macro_f1_std_pct': pct(met2['macro-f1'][1]),
            'seed': '2024-2032 (9 subject splits)',
            'source': 'results_emotion_libeer',
        })

    cols = ['dataset', 'paradigm', 'model', 'n', 'seed',
            'acc_mean_pct', 'acc_std_pct',
            'macro_f1_mean_pct', 'macro_f1_std_pct', 'source']
    write_csv(OUT_DIR / 'final_baseline_table.csv', cols, rows)
    for r in rows:
        print("| %-12s %-4s %-6s n=%-2d acc=%6.2f±%-5s macro-f1=%6.2f±%-5s |" % (
            r['dataset'], r['paradigm'], r['model'], r['n'],
            r['acc_mean_pct'] or 0, r['acc_std_pct'] or '-',
            r['macro_f1_mean_pct'] or 0, r['macro_f1_std_pct'] or '-'))

    # ---- indep multi-seed table (robustness) ----
    indep_rows = []
    for model, canonical_dir in (('DGCNN', 'DGCNN_indep'), ('GCBNet', 'GCBNet_indep')):
        dirs = [canonical_dir] + [f'{model}_indep_s{s}' for s in INDEP_SEEDS]
        present = [d for d in dirs if (RESULT_ROOT / d / 'summary.json').exists()]
        runs = []
        for d in present:
            seed, m = indep_one(d)
            runs.append((seed, m))
            indep_rows.append({'model': model, 'paradigm': 'indep', 'seed': seed,
                               'acc_pct': pct(m['acc']), 'macro_f1_pct': pct(m['macro-f1'])})
        acc = np.array([m['acc'] for _, m in runs])
        f1 = np.array([m['macro-f1'] for _, m in runs])
        indep_rows.append({'model': model, 'paradigm': 'indep', 'seed': 'mean±std',
                           'acc_pct': f'{pct(acc.mean())}±{pct(acc.std())}',
                           'macro_f1_pct': f'{pct(f1.mean())}±{pct(f1.std())}'})
    write_csv(OUT_DIR / 'indep_multi_seed.csv',
              ['model', 'paradigm', 'seed', 'acc_pct', 'macro_f1_pct'], indep_rows)

    # copy agg/all.json next to the tables for audit
    src = RESULT_ROOT / 'agg' / 'all.json'
    if src.exists():
        (OUT_DIR / 'agg_all.json').write_text(src.read_text())
    print('wrote', OUT_DIR / 'final_baseline_table.csv', 'and',
          OUT_DIR / 'indep_multi_seed.csv')


def write_csv(path, cols, rows):
    with open(path, 'w') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join(str(r[c]) for c in cols) + '\n')


if __name__ == '__main__':
    main()
