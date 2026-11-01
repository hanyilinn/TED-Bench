#!/usr/bin/env python3
import json
import statistics
import sys

for name in sys.argv[1:]:
    m = json.load(open(name, encoding='utf-8'))
    print(name, m.get('status'), m.get('classifier'), m.get('wave_normalization'))
    alphas = sorted({float(a) for v in m.get('results', {}).values() for a in v})
    for alpha in alphas:
        vals = []
        for cell in m['results'].values():
            key = min(cell, key=lambda k: abs(float(k) - alpha))
            zero = min(cell, key=lambda k: abs(float(k)))
            vals.append(cell[key]['macro-f1'] - cell[zero]['macro-f1'])
        print(f'alpha={alpha:g}', f'recovery={statistics.mean(vals):+.4f}',
              f'n={len(vals)}')
