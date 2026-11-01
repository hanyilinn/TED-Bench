#!/usr/bin/env python3
"""Combine the two locked confirmation branches and apply the planned gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def bh_two(p1, p2):
    ordered = sorted(enumerate([float(p1), float(p2)]), key=lambda x: x[1])
    raw = [0.0, 0.0]
    running = 1.0
    for rank0 in range(1, -1, -1):
        idx, p = ordered[rank0]
        running = min(running, p * 2 / (rank0 + 1))
        raw[idx] = min(running, 1.0)
    return raw


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gcb-summary', type=Path, required=True)
    p.add_argument('--dgc-summary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    reports = [json.loads(a.gcb_summary.read_text(encoding='utf-8')),
               json.loads(a.dgc_summary.read_text(encoding='utf-8'))]
    qvals = bh_two(*[x['subject_level_recovery']['wilcoxon_p_two_sided']
                     for x in reports])
    branches = []
    for report, q in zip(reports, qvals):
        rec = report['subject_level_recovery']
        deg = report['subject_level_degradation']
        classifier = report['rule']['classifier']
        success = (rec['bootstrap_mean_ci95'][0] > 0
                   and deg['bootstrap_mean_ci95'][0] > 0
                   and q < 0.05
                   and rec['positive_fraction'] >= 11 / 15)
        branches.append({
            'classifier': classifier,
            'role': ('primary' if classifier == 'GCBNet'
                     else 'alpha-transfer replication'),
            'locked_alpha': report['rule']['alpha'],
            'mean_recovery': rec['mean'],
            'recovery_ci95': rec['bootstrap_mean_ci95'],
            'recovery_positive_subjects': rec['sign_test_positive'],
            'recovery_wilcoxon_p': rec['wilcoxon_p_two_sided'],
            'recovery_bh_q_two_planned_decoders': q,
            'rank_biserial': rec['rank_biserial'],
            'mean_degradation': deg['mean'],
            'degradation_ci95': deg['bootstrap_mean_ci95'],
            'success': bool(success),
        })
    out = {
        'schema_version': 1,
        'analysis': 'emotion_parity_v2_planned_two_decoder_confirmation',
        'branches': branches,
        'primary_success': branches[0]['success'],
        'transfer_replication_success': branches[1]['success'],
        'two_decoder_parity_gate': (branches[0]['success']
                                    and branches[1]['success']),
        'interpretation': (
            'Two-decoder evidence gate achieved.'
            if branches[0]['success'] and branches[1]['success']
            else 'The planned two-decoder evidence gate was not fully achieved.'),
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
