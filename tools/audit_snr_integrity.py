"""Read-only verification of every file frozen in an SNR asset registry.

Run on the host containing the registered absolute paths. Prints a compact JSON
receipt; never loads checkpoints, changes weights, or rewrites experiment data.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def audit(registry_path, run_path):
    registry_path, run_path = Path(registry_path), Path(run_path)
    started = time.time()
    registry_hash = sha256(registry_path)
    registry = json.loads(registry_path.read_text())
    files, conflicts, failures = {}, [], []
    for group in [registry['code'], registry['assets']] + [j['assets'] for j in registry['jobs']]:
        for path, expected in group.items():
            if path in files and files[path] != expected:
                conflicts.append(path)
            files[path] = expected
    checked_bytes = 0
    for i, (path, expected) in enumerate(sorted(files.items()), 1):
        try:
            actual = sha256(path)
            checked_bytes += Path(path).stat().st_size
            if actual != expected:
                failures.append({'path': path, 'expected': expected, 'actual': actual})
        except OSError as exc:
            failures.append({'path': path, 'error': str(exc)})
        if i % 2000 == 0:
            print('HASH_PROGRESS', i, len(files), flush=True)
    manifests = {}
    for job in registry['jobs']:
        path = run_path / 'outputs' / job['id'] / 'manifest.json'
        try:
            doc = json.loads(path.read_text())
            if doc.get('status') != 'complete' or doc.get('identity', {}).get('registry_sha256') != registry_hash or doc.get('identity', {}).get('job_id') != job['id']:
                failures.append({'path': str(path), 'error': 'completion or identity mismatch'})
            manifests[job['id']] = sha256(path)
        except (OSError, ValueError) as exc:
            failures.append({'path': str(path), 'error': str(exc)})
    return {
        'scope': 'All frozen code/assets plus all output manifest completion identities; scientific/statistical validation is separate.',
        'status': 'passed' if not failures and not conflicts else 'failed',
        'started_at': started, 'finished_at': time.time(),
        'registry_sha256': registry_hash, 'unique_frozen_files': len(files),
        'bytes_hashed': checked_bytes, 'conflicting_registrations': conflicts,
        'failures': failures, 'job_manifests': manifests,
        'acceptance_sha256': sha256(run_path / 'acceptance.json'),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', required=True)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    result = audit(args.registry, args.run)
    print('AUDIT_RECEIPT_JSON=' + json.dumps(result, sort_keys=True), flush=True)
    raise SystemExit(0 if result['status'] == 'passed' else 1)
