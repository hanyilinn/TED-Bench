#!/usr/bin/env python3
"""Run fixed alpha=0.5 v6 evaluation over 15 session-3 subjects."""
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


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-root', type=Path, required=True)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--v5-lock', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--amendment', type=Path, required=True)
    p.add_argument('--evaluator', type=Path, required=True)
    p.add_argument('--gpus', nargs='+', default=['0', '1', '2', '3'])
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    protocol = json.loads(a.protocol.read_text(encoding='utf-8'))
    tasks = protocol['fixed_configuration']['parts']
    logs = a.experiment_root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    queue = {
        'created_at': datetime.now().astimezone().isoformat(),
        'protocol_sha256': sha256(a.protocol),
        'amendment_sha256': sha256(a.amendment),
        'v5_lock_sha256': sha256(a.v5_lock),
        'evaluator_sha256': sha256(a.evaluator),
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

    def one(gpu, split):
        log = logs / f'dep{split}.log'
        cmd = [a.python, str(a.evaluator), '--split', str(split),
               '--gpu', gpu, '--source-root', str(a.source_root),
               '--v5-lock', str(a.v5_lock), '--protocol', str(a.protocol),
               '--amendment', str(a.amendment),
               '--out-root', str(a.experiment_root / 'results')]
        env = dict(os.environ)
        module_dir = '/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_libeer'
        env['PYTHONPATH'] = module_dir + (
            ':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        with log.open('a', encoding='utf-8') as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                  text=True, env=env)
        return {'split': split, 'gpu': gpu, 'returncode': proc.returncode,
                'log': str(log)}

    def worker(gpu, items):
        for split in items:
            rec = one(gpu, split)
            with mutex:
                print(json.dumps(rec), flush=True)
                if rec['returncode']:
                    failures.append(rec)

    groups = {gpu: [x for i, x in enumerate(tasks)
                    if i % len(a.gpus) == gi]
              for gi, gpu in enumerate(a.gpus)}
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures = [pool.submit(worker, gpu, groups[gpu]) for gpu in a.gpus]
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
