#!/usr/bin/env python3
"""Run the versioned emotion parity residual-alpha evaluation queue."""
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
DEFAULT_EXPERIMENT = PROJECT / 'experiments/emotion_parity_v2_20260925'
DEFAULT_EVAL = (PROJECT / 'experiments/emotion_residual_alpha_v1/code'
                / 'eval_emotion_residual_alpha.py')
DENOISERS = ['EEGDnet', 'EEGIFNet', 'CT_DCENet', 'ResCNN', 'SimpleCNN']
CLASSIFIERS = ['GCBNet', 'DGCNN']
DEV_SPLITS = [2, 8, 17, 23]
CONFIRM_SPLITS = list(range(31, 46))
ALPHAS = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['dev', 'confirm'], required=True)
    p.add_argument('--experiment-root', type=Path, default=DEFAULT_EXPERIMENT)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--rule', type=Path,
                   help='required for confirm; supplies the locked alpha')
    p.add_argument('--classifiers', nargs='+', choices=CLASSIFIERS,
                   default=CLASSIFIERS)
    p.add_argument('--gpus', nargs='+', default=['0', '0', '1', '1'],
                   help='one worker per entry; repeated ids allow safe concurrency')
    p.add_argument('--splits', type=int, nargs='+',
                   help='optional audited subset, useful for a disjoint accelerator')
    p.add_argument('--queue-label', default=None,
                   help='unique queue/log label; defaults to the stage name')
    p.add_argument('--eval-script', type=Path, default=DEFAULT_EVAL)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)

    protocol = json.loads(a.protocol.read_text(encoding='utf-8'))
    if protocol.get('protocol_id') != 'emotion_parity_v2_20260925':
        raise ValueError('unexpected protocol id')
    if a.stage == 'confirm' and not a.rule:
        raise SystemExit('--rule is required for confirmation')
    if a.stage == 'dev':
        allowed_splits = DEV_SPLITS
        alphas = ALPHAS
        out_root = a.experiment_root / 'results_dev'
    else:
        rule = json.loads(a.rule.read_text(encoding='utf-8'))
        if rule.get('status') != 'locked_before_confirmation':
            raise ValueError('confirmation rule is not locked')
        if sha256(a.protocol) != rule['protocol_sha256']:
            raise ValueError('protocol hash differs from locked rule')
        allowed_splits = CONFIRM_SPLITS
        alphas = [0.0, float(rule['alpha']), 1.0]
        out_root = a.experiment_root / 'results_confirm'
    splits = list(a.splits) if a.splits else list(allowed_splits)
    if not splits or not set(splits).issubset(set(allowed_splits)):
        raise ValueError(f'splits must be a nonempty subset of {allowed_splits}')
    queue_label = a.queue_label or a.stage

    a.experiment_root.mkdir(parents=True, exist_ok=True)
    (a.experiment_root / 'logs').mkdir(exist_ok=True)
    (a.experiment_root / 'run_manifests').mkdir(exist_ok=True)
    tasks = [(split, classifier, denoiser)
             for split in splits for classifier in a.classifiers
             for denoiser in DENOISERS]
    source_root = PROJECT / 'results_emotion_artifact5'
    missing_sources = []
    for split, classifier, denoiser in tasks:
        source_dir = source_root / 'dep' / f'dep_{split}'
        manifest = source_dir / 'manifest.json'
        checkpoint = (source_dir / '_ckpt' / classifier
                      / f'denoiser_aware_{denoiser}'
                      / 'checkpoint-bestmacro-f1')
        if not manifest.exists() or not checkpoint.exists():
            missing_sources.append({'split': split, 'classifier': classifier,
                                    'denoiser': denoiser,
                                    'manifest_exists': manifest.exists(),
                                    'checkpoint_exists': checkpoint.exists()})
    if missing_sources:
        raise FileNotFoundError(f'missing source inputs: {missing_sources}')
    queue_manifest = {
        'schema_version': 1,
        'stage': a.stage,
        'created_at': datetime.now().astimezone().isoformat(),
        'protocol': str(a.protocol.resolve()),
        'protocol_sha256': sha256(a.protocol),
        'rule': str(a.rule.resolve()) if a.rule else None,
        'eval_script': str(a.eval_script.resolve()),
        'eval_script_sha256': sha256(a.eval_script),
        'experiment_root': str(a.experiment_root.resolve()),
        'gpus': a.gpus,
        'splits': splits,
        'classifiers': a.classifiers,
        'denoisers': DENOISERS,
        'alphas': alphas,
        'tasks': len(tasks),
        'source_preflight': 'all manifests and matched checkpoints present',
        'status': 'dry_run' if a.dry_run else 'running',
    }
    qpath = a.experiment_root / 'run_manifests' / f'{queue_label}_queue.json'
    qpath.write_text(json.dumps(queue_manifest, indent=2), encoding='utf-8')
    if a.dry_run:
        print(json.dumps(queue_manifest, indent=2))
        return

    lock = threading.Lock()
    failures = []

    def run_task(worker_idx, task):
        split, classifier, denoiser = task
        gpu = a.gpus[worker_idx % len(a.gpus)]
        log = (a.experiment_root / 'logs'
               / f'{queue_label}_s{split}_{classifier}_{denoiser}.log')
        cmd = [a.python, str(a.eval_script), '--dataset', 'seed',
               '--split', str(split), '--classifier', classifier,
               '--protocol', 'denoiser_aware', '--denoisers', denoiser,
               '--alphas', *[str(x) for x in alphas], '--gpu', str(gpu),
               '--out-root', str(out_root)]
        with log.open('a', encoding='utf-8') as fh:
            fh.write('\nCOMMAND ' + json.dumps(cmd) + '\n')
            fh.flush()
            proc = subprocess.run(cmd, cwd=PROJECT, stdout=fh,
                                  stderr=subprocess.STDOUT, text=True)
        return {'split': split, 'classifier': classifier,
                'denoiser': denoiser, 'gpu': gpu,
                'returncode': proc.returncode, 'log': str(log)}

    indexed = list(enumerate(tasks))
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        future_map = {
            pool.submit(run_task, idx, task): task for idx, task in indexed
        }
        for fut in as_completed(future_map):
            rec = fut.result()
            print(json.dumps(rec), flush=True)
            if rec['returncode']:
                with lock:
                    failures.append(rec)

    queue_manifest['finished_at'] = datetime.now().astimezone().isoformat()
    queue_manifest['failures'] = failures
    queue_manifest['status'] = 'complete' if not failures else 'failed'
    qpath.write_text(json.dumps(queue_manifest, indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'{len(failures)} tasks failed')


if __name__ == '__main__':
    main()
