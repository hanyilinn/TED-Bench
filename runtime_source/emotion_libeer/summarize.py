#!/usr/bin/env python3
"""Aggregate run_baseline.py summary.json shards into canonical LibEER-style
metrics.

Subject-dependent: every one of the 45 (session, subject) parts contributes one
round metric; LibEER's ``sub_result_log`` reports mean / sample-std (np.std,
ddof=0) over the 45 part accuracies.  Subject-independent: a single split
round; LibEER's ``result_log`` reports mean/std over rounds.

Usage: python3 summarize.py   (reads results_emotion_libeer/*/*summary.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULT_ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise/results_emotion_libeer')

# LibEER reference figures, keyed by (dataset, model, paradigm).  SEED refs from
# the header comments of the SEED train files / paper Table B/C; SEED-IV refs
# from the seediv header commands (DGCNN/GCBNet_train.py).
REFERENCE = {
    ('seed', 'DGCNN', 'dep'):   {'acc': (0.8255, 0.1561), 'macro-f1': (0.7989, 0.1893)},
    ('seed', 'DGCNN', 'indep'): {'acc': (0.6087, None), 'macro-f1': (0.5722, None)},
    ('seed', 'GCBNet', 'dep'):  {'acc': (0.8056, 0.1698), 'macro-f1': (0.7729, 0.2092)},
    ('seed', 'GCBNet', 'indep'): {'acc': (0.5632, None), 'macro-f1': (None, None)},
    ('seediv', 'DGCNN', 'dep'):   {'acc': (0.5239, 0.2432), 'macro-f1': (0.4594, 0.2417)},
    ('seediv', 'DGCNN', 'indep'): {'acc': (0.4254, None), 'macro-f1': (0.431, None)},
    ('seediv', 'GCBNet', 'dep'):  {'acc': (0.5328, 0.2105), 'macro-f1': (0.4626, 0.2227)},
    ('seediv', 'GCBNet', 'indep'): {'acc': (0.3227, None), 'macro-f1': (0.3289, None)},
}


def load_shards() -> dict[str, list[dict]]:
    """Group summary shards by (dataset, model, paradigm) so SEED and SEED-IV
    runs with the same model/paradigm never pollute each other's aggregation."""
    shards: dict[str, list[dict]] = {}
    for jf in sorted(RESULT_ROOT.glob('*/summary.json')):
        s = json.loads(jf.read_text())
        ds = s.get('dataset', 'seed')          # pre-dataset shards were SEED
        key = f'{ds}_{s["model"]}_{s["paradigm"]}'
        shards.setdefault(key, []).append(s)
    return shards


def agg_metrics(shards: list[dict]):
    """Return (metrics:{acc:float,macro-f1:float}, n_parts) for one config."""
    paradigm = shards[0]['paradigm']
    if paradigm == 'dep':
        accs, f1s, parts = [], [], []
        for s in shards:
            for pid, m in zip(s['part_ids'], s['per_round']):
                parts.append(pid)
                accs.append(m['acc'])
                f1s.append(m['macro-f1'])
        order = np.argsort(parts)
        accs = np.array(accs)[order]
        f1s = np.array(f1s)[order]
        return {'acc': (float(np.mean(accs)), float(np.std(accs))),
                'macro-f1': (float(np.mean(f1s)), float(np.std(f1s)))}, len(accs)
    else:
        # independent: single round (or a few); mean/std as in result_log
        vals = {m: [] for m in ('acc', 'macro-f1')}
        for s in shards:
            for r in s['per_round']:
                vals['acc'].append(r['acc'])
                vals['macro-f1'].append(r['macro-f1'])
        out = {}
        for m, v in vals.items():
            v = np.array(v)
            out[m] = (float(np.mean(v)), float(np.std(v)) if len(v) > 1 else None)
        return out, len(vals['acc'])


def main() -> None:
    shards = load_shards()
    if not shards:
        raise SystemExit('no summary.json shards found under ' + str(RESULT_ROOT))

    rows = []
    for config, runs in sorted(shards.items()):
        dataset, model, paradigm = config.split('_', 2)
        metrics, n = agg_metrics(runs)
        ref = REFERENCE.get((dataset, model, paradigm), {})
        row = {'dataset': dataset, 'model': model, 'paradigm': paradigm,
               'n_parts': n, 'metrics': metrics, 'reference': ref}
        rows.append(row)
        print(f'== {config}  (n_parts={n}) ==')
        for m, (mean, std) in metrics.items():
            rmean, rstd = ref.get(m, (None, None))
            d = '' if rmean is None else f'   LibEER ref: {rmean:.4f}' + \
                (f'±{rstd:.4f}' if rstd else '')
            print(f'   {m}: {mean:.4f}' + (f' ± {std:.4f}' if std else '') + d)

    (RESULT_ROOT / 'agg').mkdir(exist_ok=True)
    (RESULT_ROOT / 'agg' / 'all.json').write_text(
        json.dumps({'configs': rows, 'reference': {f'{k[0]}_{k[1]}_{k[2]}': v
                    for k, v in REFERENCE.items()}}, indent=2))


if __name__ == '__main__':
    main()
