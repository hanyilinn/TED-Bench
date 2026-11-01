#!/usr/bin/env python3
"""Run the fixed chanz+SimpleCNN v5 configuration on SEED session 3."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path


PROJECT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
V3 = PROJECT / 'experiments/emotion_feature_norm_v3_20260925'
RUNNER = V3 / 'code/run_artifact_split_v3.py'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--experiment-root', type=Path, required=True)
    p.add_argument('--gpus', nargs='+', default=['0', '1', '2', '3'])
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    lock = json.loads(a.lock.read_text(encoding='utf-8'))
    protocol = json.loads(a.protocol.read_text(encoding='utf-8'))
    if lock.get('status') != 'locked_before_session3_run':
        raise RuntimeError('v5 configuration is not locked')
    if lock.get('private_runner_sha256') != sha256(RUNNER):
        raise RuntimeError('private runner changed after lock')
    if lock.get('protocol_sha256') != sha256(a.protocol):
        raise RuntimeError('protocol changed after lock')
    tasks = list(lock['parts'])
    logs = a.experiment_root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    queue = {
        'schema_version': 1,
        'created_at': datetime.now().astimezone().isoformat(),
        'lock': str(a.lock.resolve()),
        'lock_sha256': sha256(a.lock),
        'protocol': str(a.protocol.resolve()),
        'protocol_sha256': sha256(a.protocol),
        'runner': str(RUNNER),
        'runner_sha256': sha256(RUNNER),
        'tasks': tasks,
        'gpus': a.gpus,
        'status': 'dry_run' if a.dry_run else 'running',
    }
    qpath = a.experiment_root / 'queue.json'
    qpath.write_text(json.dumps(queue, indent=2), encoding='utf-8')
    if a.dry_run:
        print(json.dumps(queue, indent=2))
        return
    failures = []
    mutex = threading.Lock()

    def one(gpu, part):
        log = logs / f'chanz_simplecnn_dep{part}.log'
        cmd = [a.python, str(RUNNER), 'run', '--dataset', 'seed',
               '--paradigm', 'dep', '--split', str(part),
               '--classifiers', 'GCBNet', '--denoisers', 'SimpleCNN',
               '--only-frozen', '--feat-norm', 'chanz', '--gpu', gpu,
               '--out-root', str(a.experiment_root / 'results')]
        env = dict(os.environ)
        module_dir = str(PROJECT / 'emotion_libeer')
        env['PYTHONPATH'] = module_dir + (
            ':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        with log.open('a', encoding='utf-8') as fh:
            fh.write('\nCOMMAND ' + json.dumps(cmd) + '\n')
            fh.flush()
            proc = subprocess.run(cmd, cwd=PROJECT, stdout=fh,
                                  stderr=subprocess.STDOUT, text=True, env=env)
        return {'part': part, 'gpu': gpu, 'returncode': proc.returncode,
                'log': str(log)}

    def gpu_queue(gpu, gpu_tasks):
        for part in gpu_tasks:
            rec = one(gpu, part)
            with mutex:
                print(json.dumps(rec), flush=True)
                if rec['returncode']:
                    failures.append(rec)

    groups = {gpu: [part for i, part in enumerate(tasks)
                    if i % len(a.gpus) == gi]
              for gi, gpu in enumerate(a.gpus)}
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures = [pool.submit(gpu_queue, gpu, groups[gpu]) for gpu in a.gpus]
        for future in as_completed(futures):
            future.result()
    queue['finished_at'] = datetime.now().astimezone().isoformat()
    queue['failures'] = failures
    queue['status'] = 'complete' if not failures else 'failed'
    qpath.write_text(json.dumps(queue, indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'{len(failures)} tasks failed')


if __name__ == '__main__':
    main()
