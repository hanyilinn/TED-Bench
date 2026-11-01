#!/usr/bin/env python3
"""Run the v3 train-only normalization screen on four fixed SEED splits."""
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
EXPERIMENT = PROJECT / 'experiments/emotion_feature_norm_v3_20260925'
RUNNER = EXPERIMENT / 'code/run_artifact_split_v3.py'
SPLITS = [2, 8, 17, 23]
NORMS = ['bandz', 'chanz', 'winz', 'zscore']
DENOISERS = ['EEGDnet', 'EEGIFNet', 'CT_DCENet', 'ResCNN', 'SimpleCNN']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--experiment-root', type=Path, default=EXPERIMENT)
    p.add_argument('--gpus', nargs='+', default=['0', '1', '2', '3'])
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    protocol = json.loads(a.protocol.read_text(encoding='utf-8'))
    if protocol.get('protocol_id') != 'emotion_feature_norm_v3_20260925':
        raise ValueError('unexpected protocol')
    tasks = [(norm, split) for norm in NORMS for split in SPLITS]
    a.experiment_root.mkdir(parents=True, exist_ok=True)
    (a.experiment_root / 'logs').mkdir(exist_ok=True)
    manifest = {
        'schema_version': 1,
        'created_at': datetime.now().astimezone().isoformat(),
        'protocol': str(a.protocol.resolve()),
        'protocol_sha256': sha256(a.protocol),
        'runner': str(RUNNER),
        'runner_sha256': sha256(RUNNER),
        'tasks': [{'norm': n, 'split': s} for n, s in tasks],
        'gpus': a.gpus,
        'status': 'dry_run' if a.dry_run else 'running',
    }
    qpath = a.experiment_root / 'queue.json'
    qpath.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if a.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    failures = []
    lock = threading.Lock()

    def run_task(index, task):
        norm, split = task
        gpu = a.gpus[index % len(a.gpus)]
        out_root = a.experiment_root / f'results_{norm}'
        log = a.experiment_root / 'logs' / f'{norm}_dep{split}.log'
        cmd = [a.python, str(RUNNER), 'run', '--dataset', 'seed',
               '--paradigm', 'dep', '--split', str(split),
               '--classifiers', 'GCBNet', '--denoisers', *DENOISERS,
               '--only-frozen', '--feat-norm', norm, '--gpu', gpu,
               '--out-root', str(out_root)]
        with log.open('a', encoding='utf-8') as fh:
            fh.write('\nCOMMAND ' + json.dumps(cmd) + '\n')
            fh.flush()
            env = dict(os.environ)
            module_dir = str(PROJECT / 'emotion_libeer')
            env['PYTHONPATH'] = module_dir + (
                ':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
            proc = subprocess.run(cmd, cwd=PROJECT, stdout=fh,
                                  stderr=subprocess.STDOUT, text=True,
                                  env=env)
        return {'norm': norm, 'split': split, 'gpu': gpu,
                'returncode': proc.returncode, 'log': str(log)}

    with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures = {pool.submit(run_task, i, t): t
                   for i, t in enumerate(tasks)}
        for future in as_completed(futures):
            rec = future.result()
            print(json.dumps(rec), flush=True)
            if rec['returncode']:
                with lock:
                    failures.append(rec)
    manifest['finished_at'] = datetime.now().astimezone().isoformat()
    manifest['failures'] = failures
    manifest['status'] = 'complete' if not failures else 'failed'
    qpath.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'{len(failures)} tasks failed')


if __name__ == '__main__':
    main()
