#!/usr/bin/env python3
"""Run the locked v3 normalization on the 13-subject session-1/2 holdout."""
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
DENOISERS = ['EEGDnet', 'EEGIFNet', 'CT_DCENet', 'ResCNN', 'SimpleCNN']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--experiment-root', type=Path, default=EXPERIMENT)
    p.add_argument('--gpus', nargs='+', default=['0', '1', '2', '3'])
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    lock = json.loads(a.lock.read_text(encoding='utf-8'))
    plan = json.loads(a.plan.read_text(encoding='utf-8'))
    if lock.get('status') not in {'locked_before_expansion',
                                  'locked_before_holdout'}:
        raise ValueError('normalization is not locked')
    if plan.get('plan_id') not in {
            'emotion_feature_norm_v3_subject_holdout_expansion_20260925',
            'emotion_chanz_v4_subject_holdout_20260925'}:
        raise ValueError('unexpected expansion plan')
    if lock.get('private_runner_sha256') != sha256(RUNNER):
        raise ValueError('private runner changed after lock')
    norm = lock['normalization']
    classifier = lock.get('classifier', 'GCBNet')
    if classifier not in {'GCBNet', 'DGCNN'}:
        raise ValueError(f'unsupported locked classifier {classifier}')
    splits = [int(x) for x in plan['holdout']['parts']]
    if splits != lock['expansion_splits']:
        raise ValueError('lock/plan split mismatch')
    tasks = [(norm, split) for split in splits]
    suffix = classifier.lower()
    logs_dir = a.experiment_root / f'logs_expansion_{suffix}'
    logs_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        'schema_version': 1,
        'created_at': datetime.now().astimezone().isoformat(),
        'lock': str(a.lock.resolve()),
        'lock_sha256': sha256(a.lock),
        'plan': str(a.plan.resolve()),
        'plan_sha256': sha256(a.plan),
        'runner': str(RUNNER),
        'runner_sha256': sha256(RUNNER),
        'normalization': norm,
        'classifier': classifier,
        'tasks': [{'norm': n, 'split': s} for n, s in tasks],
        'gpus': a.gpus,
        'status': 'dry_run' if a.dry_run else 'running',
    }
    qpath = a.experiment_root / f'expansion_queue_{suffix}.json'
    qpath.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if a.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    failures = []
    mutex = threading.Lock()

    def run_task(gpu, task):
        norm, split = task
        out_root = a.experiment_root / \
            f'expansion_results_{norm}_{suffix}'
        log = logs_dir / f'{norm}_dep{split}.log'
        cmd = [a.python, str(RUNNER), 'run', '--dataset', 'seed',
               '--paradigm', 'dep', '--split', str(split),
               '--classifiers', classifier, '--denoisers', *DENOISERS,
               '--only-frozen', '--feat-norm', norm, '--gpu', gpu,
               '--out-root', str(out_root)]
        env = dict(os.environ)
        module_dir = str(PROJECT / 'emotion_libeer')
        env['PYTHONPATH'] = module_dir + (
            ':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        with log.open('a', encoding='utf-8') as fh:
            fh.write('\nCOMMAND ' + json.dumps(cmd) + '\n')
            fh.flush()
            proc = subprocess.run(cmd, cwd=PROJECT, stdout=fh,
                                  stderr=subprocess.STDOUT, text=True,
                                  env=env)
        return {'norm': norm, 'split': split, 'gpu': gpu,
                'returncode': proc.returncode, 'log': str(log)}

    # One sequential worker per physical GPU.  Binding a GPU by task index in a
    # shared task pool can put two jobs on the same card when runtimes differ.
    # A per-GPU queue makes that impossible while retaining four-way parallelism.
    def run_gpu_queue(gpu, gpu_tasks):
        out = []
        for task in gpu_tasks:
            rec = run_task(gpu, task)
            with mutex:
                print(json.dumps(rec), flush=True)
                if rec['returncode']:
                    failures.append(rec)
            out.append(rec)
        return out

    gpu_queues = {
        gpu: [task for index, task in enumerate(tasks)
              if index % len(a.gpus) == gpu_index]
        for gpu_index, gpu in enumerate(a.gpus)
    }
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures = [pool.submit(run_gpu_queue, gpu, gpu_queues[gpu])
                   for gpu in a.gpus]
        for future in as_completed(futures):
            future.result()
    manifest['finished_at'] = datetime.now().astimezone().isoformat()
    manifest['failures'] = failures
    manifest['status'] = 'complete' if not failures else 'failed'
    qpath.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'{len(failures)} tasks failed')


if __name__ == '__main__':
    main()
