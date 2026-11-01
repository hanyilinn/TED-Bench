#!/usr/bin/env python3
"""Conditionally freeze the no-retuning DGCNN transfer after GCBNet success."""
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
    p.add_argument('--primary-summary', type=Path, required=True)
    p.add_argument('--primary-lock', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--runner', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    summary = json.loads(a.primary_summary.read_text(encoding='utf-8'))
    primary = json.loads(a.primary_lock.read_text(encoding='utf-8'))
    plan = json.loads(a.protocol.read_text(encoding='utf-8'))
    if not summary.get('success'):
        raise RuntimeError('primary GCBNet holdout failed; secondary must not run')
    if primary.get('branch_id') != 'emotion_chanz_v4_gcbnet_primary':
        raise RuntimeError('unexpected primary lock')
    if plan.get('plan_id') != 'emotion_chanz_v4_subject_holdout_20260925':
        raise RuntimeError('unexpected protocol')
    lock = {
        'schema_version': 1,
        'branch_id': 'emotion_chanz_v4_dgcnn_transfer_secondary',
        'status': 'locked_before_holdout',
        'locked_at': datetime.now().astimezone().isoformat(),
        'dataset': 'seed',
        'classifier': 'DGCNN',
        'training_protocol': 'frozen_clean',
        'normalization': primary['normalization'],
        'denoisers': primary['denoisers'],
        'artifacts': primary['artifacts'],
        'snr_db': primary['snr_db'],
        'development_splits': primary['development_splits'],
        'expansion_splits': primary['expansion_splits'],
        'primary_summary_sha256': sha256(a.primary_summary),
        'primary_lock_sha256': sha256(a.primary_lock),
        'holdout_protocol_sha256': sha256(a.protocol),
        'private_runner_sha256': sha256(a.runner),
        'selection_disclosure':
            'conditional cross-decoder transfer declared before primary holdout analysis; no DGCNN retuning',
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(lock, indent=2), encoding='utf-8')
    print(json.dumps(lock, indent=2))


if __name__ == '__main__':
    main()
