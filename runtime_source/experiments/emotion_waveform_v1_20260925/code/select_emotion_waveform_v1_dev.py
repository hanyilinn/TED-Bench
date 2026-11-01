#!/usr/bin/env python3
"""Choose one locked normalization/alpha candidate per waveform decoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    sources = {
        'none': a.experiment / 'analysis_dev_alpha' / 'summary.json',
        'train_channel_z': (a.experiment /
                            'analysis_dev_preprocess_alpha_train_channel_z' /
                            'summary.json'),
        'window_global_z': (a.experiment /
                            'analysis_dev_preprocess_alpha_window_global_z' /
                            'summary.json'),
    }
    simplicity = {'none': 2, 'train_channel_z': 1, 'window_global_z': 0}
    candidates = []
    for norm, path in sources.items():
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        for row in data['aggregates']:
            item = dict(row)
            item['wave_norm'] = norm
            item['source_analysis'] = str(path)
            item['basic_eligible'] = (
                row['clean']['mean'] >= 0.45 and
                row['degradation']['mean'] >= 0.03)
            candidates.append(item)
    selected = {}
    for clf in ('TSception', 'DeepConvNet'):
        pool = [x for x in candidates if x['classifier'] == clf]
        if not pool:
            raise SystemExit(f'no candidates for {clf}')
        eligible = [x for x in pool if x['basic_eligible']] or pool
        selected[clf] = max(
            eligible,
            key=lambda x: (x['development_gate_pass'],
                           x['recovery']['mean'], x['clean']['mean'],
                           simplicity[x['wave_norm']], -x['alpha']))
    payload = {
        'development_only': True,
        'selection_rule': ('prefer full development-gate pass; otherwise '
                           'maximize recovery among clean/degradation-eligible '
                           'candidates, then clean score, simpler normalization, '
                           'and smaller alpha'),
        'selected': selected,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
