#!/usr/bin/env python3
"""Freeze the disclosed post-v3 chanz candidate before holdout evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--development-summary', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--runner', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    report = json.loads(a.development_summary.read_text(encoding='utf-8'))
    plan = json.loads(a.protocol.read_text(encoding='utf-8'))
    if report.get('gate_pass') or report.get('selected_normalization') is not None:
        raise RuntimeError('v3 must be recorded as failed, not reinterpreted')
    if plan.get('plan_id') != 'emotion_chanz_v4_subject_holdout_20260925':
        raise ValueError('unexpected v4 protocol')
    items = {x['normalization']: x for x in report['normalizations']}
    chanz = items['chanz']
    false_checks = [k for k, v in chanz['gate_checks'].items() if not v]
    if false_checks != ['degradation_mean']:
        raise RuntimeError(f'chanz failure pattern changed: {false_checks}')
    shortfall = 0.05 - float(chanz['degradation']['mean'])
    if not (0 < shortfall <= 0.005):
        raise RuntimeError(f'chanz degradation shortfall outside disclosed band: {shortfall}')
    if chanz['recovery']['mean'] < 0.04 or \
            chanz['recovery']['positive_fraction'] < 0.75 or \
            chanz['denoisers_with_positive_mean_recovery'] < 4:
        raise RuntimeError('chanz no longer matches disclosed candidate evidence')
    lock = {
        'schema_version': 1,
        'branch_id': 'emotion_chanz_v4_gcbnet_primary',
        'status': 'locked_before_holdout',
        'locked_at': datetime.now().astimezone().isoformat(),
        'dataset': 'seed',
        'classifier': 'GCBNet',
        'training_protocol': 'frozen_clean',
        'normalization': 'chanz',
        'denoisers': plan['conditions']['denoisers'],
        'artifacts': plan['conditions']['artifacts'],
        'snr_db': plan['conditions']['snr_db'],
        'development_splits': [2, 8, 17, 23],
        'expansion_splits': plan['holdout']['parts'],
        'candidate_development_record': {
            'clean': chanz['clean'],
            'degradation': chanz['degradation'],
            'recovery': chanz['recovery'],
            'positive_denoisers': chanz[
                'denoisers_with_positive_mean_recovery'],
            'failed_checks': false_checks,
            'degradation_shortfall_from_v3_gate': shortfall,
        },
        'development_report_sha256': sha256(a.development_summary),
        'holdout_protocol_sha256': sha256(a.protocol),
        'private_runner_sha256': sha256(a.runner),
        'selection_disclosure':
            'post-v3 candidate; v3 gate remained failed; holdout untouched at lock time',
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(lock, indent=2), encoding='utf-8')
    print(json.dumps(lock, indent=2))


if __name__ == '__main__':
    main()
