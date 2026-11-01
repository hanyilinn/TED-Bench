#!/usr/bin/env python3
"""Two-lane queue for the Stage-1 (idea-2) per-part fine-tuning runs.

Consumes a cell list (part, denoiser, noise), skipping cells whose checkpoint
already exists under checkpoints_finetuned/emotion_seed_p{part}/{noise}_{den}
_finetuned.pkl, and runs at most one run_ft.py per GPU lane concurrently.

Usage:
  cd emotion_libeer
  CUDA_VISIBLE_DEVICES='' python3 stage1_idea2_ft/run_ft_queue.py \
      --parts 1 10 19 27 36 45 --gpus 1 3 --epochs 15
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

FT_ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise/denoisers/checkpoints_finetuned')
HERE = Path(__file__).resolve().parent
DEN_PAIRS = [('EEGDnet', 'EOG'), ('EEGDnet', 'EMG'),
             ('CT_DCENet', 'EOG'), ('CT_DCENet', 'EMG')]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parts', type=int, nargs='+', default=[1, 10, 19, 27, 36, 45])
    p.add_argument('--gpus', type=int, nargs='+', default=[1, 3],
                   help='physical GPU ids (CUDA_VISIBLE_DEVICES per lane)')
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--seed', type=int, default=20240904)
    p.add_argument('--noises', nargs='+', default=['EOG', 'EMG'],
                   help='restrict to these noise types (e.g. EOG-only run)')
    p.add_argument('--check', action='store_true',
                   help='list pending cells and exit (no runs)')
    a = p.parse_args(argv)

    pending = []
    for part in a.parts:
        for den, noise in DEN_PAIRS:
            if noise not in a.noises:
                continue
            ck = FT_ROOT / f'emotion_seed_p{part}' / f'{noise}_{den}_finetuned.pkl'
            if ck.exists():
                print(f'[queue] skip done {part}/{den}/{noise}', flush=True)
            else:
                pending.append((part, den, noise))
    print(f'[queue] pending cells: {len(pending)}', flush=True)
    if a.check:
        for c in pending:
            print('  ', c)
        return

    run_py = HERE / 'run_ft.py'
    lanes = {g: None for g in a.gpus}
    n_done = 0
    t0 = time.time()
    while pending or any(lanes.values()):
        # launch into free lanes
        for g in list(lanes):
            if lanes[g] is None and pending:
                part, den, noise = pending.pop(0)
                env = {'CUDA_VISIBLE_DEVICES': str(g)}
                log = Path(f'/tmp/ft_{part}_{den}_{noise}.log')
                with log.open('w') as fh:
                    proc = subprocess.Popen(
                        [sys.executable, str(run_py), '--part', str(part),
                         '--den', den, '--noise', noise,
                         '--epochs', str(a.epochs), '--seed', str(a.seed),
                         '--device', 'cuda:0'],
                        stdout=fh, stderr=subprocess.STDOUT, env=env)
                lanes[g] = (proc, part, den, noise)
                print(f'[queue] lane GPU{g} started {part}/{den}/{noise} '
                      f'({time.time()-t0:.0f}s)', flush=True)
        # reap finished lanes
        time.sleep(20)
        for g in list(lanes):
            if lanes[g] is None:
                continue            # idle lane (finished, nothing pending)
            proc, part, den, noise = lanes[g]
            if proc.poll() is not None:
                rc = proc.returncode
                lanes[g] = None
                n_done += 1
                print(f'[queue] lane GPU{g} finished {part}/{den}/{noise} '
                      f'rc={rc} ({time.time()-t0:.0f}s; done {n_done})',
                      flush=True)
    print(f'[queue] ALL DONE cells={n_done} in '
          f'{(time.time()-t0)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
