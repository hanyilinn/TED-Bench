#!/usr/bin/env python3
"""Freeze the v5 SimpleCNN/chanz session-3 stress test before execution."""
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
    p.add_argument('--v4-summary', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--runner', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    v4 = json.loads(a.v4_summary.read_text(encoding='utf-8'))
    protocol = json.loads(a.protocol.read_text(encoding='utf-8'))
    if v4.get('success'):
        raise RuntimeError('v5 is only the disclosed follow-up to failed v4')
    simple = v4['recovery_by_denoiser']['SimpleCNN']
    if abs(simple['mean'] - 0.03308967751715101) > 1e-12 or \
            simple['positive_n'] != 11 or \
            abs(simple['wilcoxon_two_sided_p'] - 0.057373046875) > 1e-12:
        raise RuntimeError('v4 SimpleCNN evidence differs from disclosure')
    if protocol.get('protocol_id') != \
            'emotion_chanz_simplecnn_v5_session3_20260925':
        raise RuntimeError('unexpected protocol')
    ev = protocol['evaluation']
    lock = {
        'schema_version': 1,
        'branch_id': 'emotion_chanz_simplecnn_v5_session3',
        'status': 'locked_before_session3_run',
        'locked_at': datetime.now().astimezone().isoformat(),
        'dataset': 'seed',
        'classifier': ev['classifier'],
        'training_protocol': ev['training_protocol'],
        'normalization': ev['normalization'],
        'denoisers': [ev['denoiser']],
        'artifacts': ev['artifacts'],
        'snr_db': ev['snr_db'],
        'parts': ev['parts'],
        'v4_summary_sha256': sha256(a.v4_summary),
        'protocol_sha256': sha256(a.protocol),
        'private_runner_sha256': sha256(a.runner),
        'selection_disclosure': protocol['candidate_generation']['disclosure'],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(lock, indent=2), encoding='utf-8')
    print(json.dumps(lock, indent=2))


if __name__ == '__main__':
    main()
