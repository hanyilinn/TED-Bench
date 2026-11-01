#!/usr/bin/env python3
"""Compute the SEED-IV dep-grid denoised needs and write per-GPU --needs JSONs
for an overlap prep on GPU2/GPU3 while the SEED indep3 grids still train.

Mirrors run_seediv_pipeline.union_dep_denoise_needs() exactly (same geom /
split_needs / feature_exists dedup), but partitions across a caller-specified
GPU subset so the work overlaps the running indep seeds.  Resume-safe: only
uncached features are listed.  Idempotent with the pipeline's own later prep.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import libeer_common as lc               # noqa: E402
import run_artifact_split as ras         # noqa: E402

lc.set_dataset('seediv')


def plan_needs(part: int) -> list[dict]:
    geom = ras.geom_for('dep', part)
    with contextlib.redirect_stdout(sys.stderr):
        needs = ras.split_needs(geom, ras.CLASSIFIERS)
    out = [r for r in needs if r['kind'] == 'denoised']
    fresh = []
    for r in out:
        cond = ('denoised', r['denoiser'], r['noise'], float(r['snr']))
        if not lc.feature_exists(cond, r['session0'], r['subject0'],
                                 r['trial0']):
            fresh.append(r)
    return fresh


def main():
    gpus = [int(x) for x in sys.argv[1:]] or [2, 3]
    out = []
    for part in range(1, 46):
        out += plan_needs(part)
    logdir = ROOT / 'logs_artifact'
    logdir.mkdir(exist_ok=True)
    for i, g in enumerate(gpus):
        chunk = out[i::len(gpus)]
        p = logdir / f'seediv_prep_dep_overlap_g{g}.json'
        p.write_text(json.dumps(chunk))
        print(f'g{g}: {len(chunk)} records -> {p}', flush=True)
    print(f'total dep denoised needs (uncached): {len(out)}', flush=True)


if __name__ == '__main__':
    main()
