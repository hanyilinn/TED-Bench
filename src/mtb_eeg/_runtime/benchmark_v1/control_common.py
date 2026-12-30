"""Shared provenance and atomic-output helpers for supplemental control replays."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fixed_f1(metrics, n_classes):
    return sum(float(metrics.get(f'f1_class_{i}', 0.)) for i in range(n_classes)) / n_classes


def close(got, expected, label):
    import math
    if not math.isfinite(float(got)) or abs(float(got) - float(expected)) > 1e-7:
        raise ValueError(f'Historical parity failed: {label}: {got} != {expected}')


def begin(registry_path, job_id, output, worker, pilot):
    from mtb_eeg._runtime import file_lock as fcntl
    from benchmark_v1.freeze import verify
    registry = read(registry_path)
    if registry['contract_sha256'] != verify():
        raise ValueError('Registry contract differs')
    if registry['amendment_sha256'] != file_sha(Path(__file__).with_name('amendment_002.json')):
        raise ValueError('Registry amendment differs')
    job = next(j for j in registry['jobs'] if j['id'] == job_id)
    for path, expected in {**registry['shared_code'], **job['assets']}.items():
        if file_sha(path) != expected:
            raise ValueError('Frozen asset changed: ' + path)
    identity = {'registry_sha256': file_sha(registry_path), 'job_id': job_id,
                'contract_sha256': registry['contract_sha256'],
                'amendment_sha256': registry['amendment_sha256'],
                'worker_sha256': file_sha(worker), 'common_sha256': file_sha(__file__),
                'classical_sha256': file_sha(Path(__file__).with_name('classical.py')),
                'pilot': pilot}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_suffix('.lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if output.exists():
        out = read(output)
        if out['identity'] != identity:
            raise ValueError('Refusing changed replay identity')
    else:
        out = {'identity': identity, 'task': job['task'], 'job': job,
               'status': 'running', 'started_at': time.time(), 'pid': os.getpid(),
               'clean': {}, 'clean_processed': {}, 'conditions': {}, 'parity': {}}
        atomic(output, out)
    return registry, job, out, lock


def finish(path, out):
    out.update(status='complete', finished_at=time.time())
    atomic(path, out)
    print('COMPLETE', out['job']['id'], flush=True)
