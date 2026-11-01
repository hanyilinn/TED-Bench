#!/usr/bin/env python3
"""Emit the union of artifact feature needs over a range of dep splits, as one
JSON list for prepare_denoised_features.py --needs.  Records are deduplicated.
Usage: python3 gen_dep_union.py --first 2 --last 45 > /tmp/needs_dep_union.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_artifact_split as ras  # noqa: E402


def _part_needs(part: int) -> list[dict]:
    geom = ras.geom_for('dep', part)
    with contextlib.redirect_stdout(sys.stderr):
        return ras.split_needs(geom, ras.CLASSIFIERS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--first', type=int, default=1)
    p.add_argument('--last', type=int, default=45)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--dataset', choices=['seed', 'seediv'], default='seed',
                   help='which feature/waveform cache the union is for.  The '
                        'split geometry is dataset-independent (geom_for reads '
                        'only the part number), so this only picks the cache '
                        'root -- but it must be set HERE, before the pool is '
                        'forked, or every worker reads the other dataset.')
    a = p.parse_args()

    # `import libeer_common` is what run_artifact_split already did; reuse its
    # module object rather than importing a second copy (two copies would hold
    # two different WINDOW_ROOT globals).
    ras.lc.set_dataset(a.dataset)
    parts = list(range(a.first, a.last + 1))
    seen = set()
    out = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_part_needs, part): part for part in parts}
        for i, f in enumerate(cf.as_completed(futs), 1):
            for r in f.result():
                key = (r['kind'], r.get('denoiser'), r['session0'],
                       r['subject0'], r['trial0'], r['noise'], round(r['snr'], 2))
                if key in seen:
                    continue
                seen.add(key)
                out.append(r)
            print(f'[union] {i}/{len(parts)} part={futs[f]} '
                  f'union_so_far={len(out)}', flush=True, file=sys.stderr)
    print(__import__('json').dumps(out))


if __name__ == '__main__':
    main()
