#!/usr/bin/env python3
"""Create targeted float32 cache needs for residual-alpha development splits."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
sys.path.insert(0, str(PROJECT / 'emotion_libeer'))

import libeer_common as lc  # noqa: E402
import run_artifact_split as ras  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['seed', 'seediv'], required=True)
    p.add_argument('--splits', type=int, nargs='+', required=True)
    p.add_argument('--denoisers', nargs='*', default=[])
    p.add_argument('--noise-types', nargs='+', required=True)
    p.add_argument('--snr', type=float, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    # LibEER changes cwd while importing model/data modules.  Freeze the
    # requested destination at invocation time so a relative --output cannot
    # silently land under github_reference/LibEER/LibEER.
    invocation_cwd = Path.cwd()
    output = a.output if a.output.is_absolute() else invocation_cwd / a.output
    output = output.resolve()

    lc.set_dataset(a.dataset)
    records = []
    seen = set()
    split_summary = {}
    for split in a.splits:
        geom = ras.geom_for('dep', split)
        _, labels, _, _, _ = ras.load_clean_scope(geom)
        _, test_units, _ = ras.split_tts(geom, labels)
        split_summary[str(split)] = [int(u) for u in test_units]
        for unit in test_units:
            for subject0, trial0 in ras._unit_trials(unit, geom):
                for noise in a.noise_types:
                    for snr in a.snr:
                        noisy = dict(kind='noisy', session0=geom['s0'],
                                     subject0=subject0, trial0=trial0,
                                     noise=noise, snr=float(snr))
                        key = tuple(sorted(noisy.items()))
                        if key not in seen:
                            seen.add(key)
                            records.append(noisy)
                        for denoiser in a.denoisers:
                            den = dict(kind='denoised', denoiser=denoiser,
                                       session0=geom['s0'], subject0=subject0,
                                       trial0=trial0, noise=noise,
                                       snr=float(snr))
                            key = tuple(sorted(den.items()))
                            if key not in seen:
                                seen.add(key)
                                records.append(den)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2), encoding='utf-8')
    meta = {
        'dataset': a.dataset,
        'splits': a.splits,
        'test_units': split_summary,
        'denoisers': a.denoisers,
        'noise_types': a.noise_types,
        'snr': a.snr,
        'records': len(records),
        'output': str(output),
    }
    output.with_suffix('.meta.json').write_text(
        json.dumps(meta, indent=2), encoding='utf-8')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
