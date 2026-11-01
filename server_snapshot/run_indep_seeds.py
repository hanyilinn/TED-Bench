#!/usr/bin/env python3
"""Run the indep subject-split seeds of the emotion denoising grid.

Each indep split trains both classifiers on the whole session-1 subject pool
(9/3/3 train/val/test), so one split at a time per GPU.  ``--seeds`` lists the
subject-shuffle seeds; every seed is pinned to one of the given physical GPUs
(GPU0 belongs to another user and is excluded by default).  A seed that exits
without a complete manifest is re-queued (up to ``--max-fails``).

Usage:
  CUDA_VISIBLE_DEVICES=1 python3 emotion_libeer/run_artifact_split.py run \\
      --dataset seediv --paradigm indep --split 2024 --classifiers DGCNN GCBNet
  python3 emotion_libeer/run_indep_seeds.py --dataset seediv \\
      --seeds 2024 2025 2026 --gpus 1 2 3
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import libeer_common as lc               # noqa: E402
import run_artifact_split as ras         # noqa: E402

LOGDIR = HERE.parent / 'logs_artifact'
LOGDIR.mkdir(exist_ok=True)
POLL_S = 60


def stamp() -> str:
    return datetime.now().strftime('%H:%M:%S')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['seed', 'seediv'], default='seed')
    p.add_argument('--seeds', type=int, nargs='+',
                   default=[2024, 2025, 2026])
    p.add_argument('--gpus', type=int, nargs='+', default=[1, 2, 3])
    p.add_argument('--max-fails', type=int, default=3)
    p.add_argument('--classifiers', nargs='+', choices=list(lc.ALL_CLASSIFIERS),
                   default=list(lc.CLASSIFIERS),
                   help="default keeps the published DE-arm behaviour")
    p.add_argument('--out-root', default=None)
    p.add_argument('--only-frozen', action='store_true',
                   help='train/evaluate only the frozen_clean protocol; the '
                        'scope is recorded in the manifest so a later full run '
                        'still trains the rest (see ras.scope_covers).')
    a = p.parse_args()
    lc.set_dataset(a.dataset)
    root = Path(a.out_root) if a.out_root else ras.DATASET_ROOT[a.dataset]
    wanted_scope = 'frozen_only' if a.only_frozen else 'all'

    def split_complete(seed: int) -> bool:
        mpath = root / 'indep' / f'indep_{seed}' / 'manifest.json'
        if not mpath.exists():
            return False
        try:
            m = json.loads(mpath.read_text())
        except json.JSONDecodeError:
            return False
        return (m.get('status') == 'complete'
                and ras.scope_covers(m.get('protocols_run'), wanted_scope)
                and ras.classifiers_covered(m, a.classifiers))

    def launch(seed: int, gpu: int) -> subprocess.Popen:
        log = open(LOGDIR / f'indep_grid_s{seed}.log', 'a')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        cmd = [sys.executable, 'emotion_libeer/run_artifact_split.py', 'run',
               '--dataset', a.dataset, '--paradigm', 'indep', '--split', str(seed),
               '--classifiers', *a.classifiers, '--gpu', '0',
               '--out-root', str(root)]
        if a.only_frozen:
            cmd.append('--only-frozen')
        print(f'[{stamp()}] launch indep_{seed} on GPU{gpu}', flush=True)
        return subprocess.Popen(cmd, cwd=str(HERE.parent), env=env,
                                stdout=log, stderr=subprocess.STDOUT)

    todo = [s for s in a.seeds if not split_complete(s)]
    print(f'[{stamp()}] indep-seeds watcher: seeds={a.seeds} '
          f'remaining={len(todo)} gpus={a.gpus}', flush=True)
    running = {}                       # Popen -> (seed, gpu)
    fails = {}
    while todo or running:
        # reap
        for proc in list(running):
            rc = proc.poll()
            if rc is None:
                continue
            seed, gpu = running.pop(proc)
            if split_complete(seed):
                print(f'[{stamp()}] indep_{seed} COMPLETE on GPU{gpu} (rc={rc})',
                      flush=True)
                fails.pop(seed, None)
            else:
                fails[seed] = fails.get(seed, 0) + 1
                if fails[seed] <= a.max_fails and seed not in todo:
                    print(f'[{stamp()}] indep_{seed} rc={rc} without complete '
                          f'(fails={fails[seed]}); re-queue', flush=True)
                    todo.append(seed)
                elif fails[seed] > a.max_fails:
                    print(f'[{stamp()}] indep_{seed} giving up after '
                          f'{fails[seed]} fails -- manual check', flush=True)
        # dispatch: each GPU takes one seed (indep splits are heavy)
        while todo and len(running) < len(a.gpus):
            used = {g for _, g in running.values()}
            for gpu in a.gpus:
                if gpu in used:
                    continue
                seed = todo.pop(0)
                running[launch(seed, gpu)] = (seed, gpu)
                break
        time.sleep(POLL_S)
    print(f'[{stamp()}] indep-seeds watcher DONE', flush=True)


if __name__ == '__main__':
    main()
