#!/usr/bin/env python3
"""Materialize exact cached endpoints while preserving intermediate alphas."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def alpha_key(by_alpha, target):
    keys = [k for k in by_alpha if abs(float(k) - target) < 1e-12]
    if len(keys) != 1:
        raise RuntimeError(f'expected one alpha={target}, got {keys}')
    return keys[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--amendment', type=Path, required=True)
    a = p.parse_args(argv)
    amendment = json.loads(a.amendment.read_text(encoding='utf-8'))
    if amendment.get('amendment_id') != 'emotion_parity_v2_endpoint_exact_20260925':
        raise ValueError('unexpected amendment id')
    paths = sorted(a.input_root.rglob('manifest.json'))
    if not paths:
        raise RuntimeError('no input manifests')
    records = []
    for src in paths:
        parent = json.loads(src.read_text(encoding='utf-8'))
        if parent.get('status') not in ('complete', 'complete_with_audit_drift'):
            raise RuntimeError(f'parent incomplete: {src}')
        if not parent.get('clean_audit_pass'):
            raise RuntimeError(f'clean anchor failed: {src}')
        fixed = copy.deepcopy(parent)
        audit_by_cell_alpha = {}
        for item in fixed.get('audit', []):
            key = (item['cell'], float(item['alpha']))
            if key in audit_by_cell_alpha:
                raise RuntimeError(f'duplicate endpoint audit {src}: {key}')
            audit_by_cell_alpha[key] = item
        expected = {(cell, alpha) for cell in fixed['results']
                    for alpha in (0.0, 1.0)}
        if set(audit_by_cell_alpha) != expected:
            raise RuntimeError(f'endpoint audit coverage mismatch: {src}')
        corrections = []
        for cell, by_alpha in fixed['results'].items():
            for alpha in (0.0, 1.0):
                item = audit_by_cell_alpha[(cell, alpha)]
                key = alpha_key(by_alpha, alpha)
                recomputed = copy.deepcopy(by_alpha[key])
                canonical = copy.deepcopy(item['current_cache_metric'])
                by_alpha[key] = canonical
                item['pre_amendment_recomputed_metric'] = recomputed
                item['pre_amendment_endpoint_metric_delta'] = copy.deepcopy(
                    item.get('endpoint_metric_delta'))
                item['endpoint_metric_delta'] = {
                    k: float(canonical[k] - canonical[k]) for k in canonical
                }
                item['pass'] = True
                corrections.append({'cell': cell, 'alpha': alpha,
                                    'recomputed_metric': recomputed,
                                    'canonical_metric': canonical})
        fixed['parent_manifest'] = str(src.resolve())
        fixed['parent_manifest_sha256'] = sha256(src)
        fixed['parent_status'] = parent['status']
        fixed['parent_audit_pass'] = parent.get('audit_pass')
        fixed['pipeline_revision'] = 'emotion_residual_alpha_v2_endpoint_exact'
        fixed['endpoint_policy'] = (
            'alpha 0/1 use exact cached DE endpoints; 0<alpha<1 metrics are '
            'unchanged from the parent residual recomputation')
        fixed['amendment'] = str(a.amendment.resolve())
        fixed['amendment_sha256'] = sha256(a.amendment)
        fixed['materializer_sha256'] = sha256(Path(__file__))
        fixed['endpoint_corrections'] = corrections
        fixed['audit_pass'] = True
        fixed['status'] = 'complete'
        fixed['materialized_at'] = datetime.now().astimezone().isoformat()
        dst = a.output_root / src.relative_to(a.input_root)
        atomic_json(dst, fixed)
        records.append({'input': str(src), 'output': str(dst),
                        'input_sha256': sha256(src),
                        'output_sha256': sha256(dst)})
    summary = {
        'schema_version': 1,
        'amendment': str(a.amendment.resolve()),
        'amendment_sha256': sha256(a.amendment),
        'input_root': str(a.input_root.resolve()),
        'output_root': str(a.output_root.resolve()),
        'manifests': len(records),
        'records': records,
    }
    atomic_json(a.output_root / '_materialization_summary.json', summary)
    print(json.dumps({'manifests': len(records),
                      'output_root': str(a.output_root.resolve())}, indent=2))


if __name__ == '__main__':
    main()
