#!/usr/bin/env python3
"""Rolling dep-grid scheduler for the SEED emotion denoising benchmark.

Launches ``run_artifact_split.py run`` for dep splits 2..45 as soon as (a) a
free GPU slot exists and (b) every condition feature that split consumes is
present on disk (split 1 is the validated pilot / reusable via complete-skip).

Each split runs all requested classifiers in one process (manifest is per-split,
so they must share a process to avoid the "already running" flock / premature
complete).  Split processes are small (tiny models, short epochs), so up to
``per_gpu`` splits share one GPU with the denoise prep and the seediv/anchor
runs already on the machine.

Slots are GPUs 1/2/3 (GPU0 belongs to another user).  A device takes a second
concurrent split only while it reports >= MEM_GUARD free MiB.  The scheduler
recomputes readiness every loop (~seconds) and re-queues a part that exits
without a complete manifest (missing-feature race / transient error), backing
off after repeated failures.

Usage:  python3 emotion_libeer/roll_dep_grid.py [--dataset seed|seediv]
        [--per-gpu 2] [--classifiers ...] [--out-root DIR]
Log:    logs_artifact/dep_grid.log
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))     # project root (utils/, denoisers/)
sys.path.insert(0, str(HERE))

import libeer_common as lc               # noqa: E402
import run_artifact_split as ras         # noqa: E402

RESULT_ROOT = ras.RESULT_ROOT
LOGDIR = HERE.parent / 'logs_artifact'   # absolute: LibEER imports may chdir
LOGDIR.mkdir(exist_ok=True)
DEVICES = (1, 2, 3)                      # physical GPUs; GPU0 is another user's
MEM_GUARD = 2500                         # MiB free required for a 2nd slot/GPU
POLL_S = 25
CLASSIFIERS = list(lc.CLASSIFIERS)       # reassigned by --classifiers in main()
only_frozen = False                      # reassigned by --only-frozen in main()


def parts_all() -> list[int]:
    return list(range(1, 46))


def split_complete(part: int) -> bool:
    """Has this split been run to the SCOPE, and for the CLASSIFIERS, asked for?

    Two claims have to hold, and each has its own way of going wrong silently:

    - A frozen-only manifest is complete in its own right but must not satisfy a
      full-grid request (see run_artifact_split.scope_covers).
    - A manifest trained for another arm is complete in its own right but must
      not satisfy this arm's request.  Both arms share the split geometry, so
      pointing this scheduler at a root that already holds the DE-arm grid would
      otherwise mark all 45 parts done, train nothing, and print the finished
      banner.  See run_artifact_split.classifiers_covered.
    """
    mpath = RESULT_ROOT / 'dep' / f'dep_{part}' / 'manifest.json'
    if not mpath.exists():
        return False
    try:
        m = json.loads(mpath.read_text())
    except json.JSONDecodeError:
        return False
    return (m.get('status') == 'complete'
            and ras.scope_covers(m.get('protocols_run'),
                                 'frozen_only' if only_frozen else 'all')
            and ras.classifiers_covered(m, CLASSIFIERS))


def missing_count(part: int) -> int:
    """Number of cached arrays this split still lacks (0 == runnable).

    `split_needs` is classifier-independent (the wave cache mirrors the DE
    cache window for window), but WHICH cache a record has to be present in is
    not: a raw-waveform arm reads emotion_waveforms_v1*, so a split is only
    runnable for it once the windows -- noisy/denoised AND clean -- are on
    disk.  Counting only features would report such a split ready and hand the
    scheduler a guaranteed crash.
    """
    geom = ras.geom_for('dep', part)
    with contextlib.redirect_stdout(sys.stderr):
        needs = ras.split_needs(geom, CLASSIFIERS)
    wave = any(c in ras.rb.WAVE_MODELS for c in CLASSIFIERS)
    miss = 0
    for r in needs:
        cond = (('denoised', r['denoiser'], r['noise'], float(r['snr']))
                if r['kind'] == 'denoised'
                else ('noisy', r['noise'], float(r['snr'])))
        s, sb, t = r['session0'], r['subject0'], r['trial0']
        if not lc.feature_exists(cond, s, sb, t):
            miss += 1
        elif wave and not lc.window_exists(cond, s, sb, t):
            miss += 1
    if wave:
        # split_needs covers only the noisy/denoised side; a wave arm also loads
        # the clean side.  A dep part's clean scope is exactly its own subject's
        # NTRIAL trials (load_clean_scope_trials, unit == 'trial'), NOT all 15
        # subjects -- demanding the whole session here would leave
        # missing_count > 0 on a perfectly runnable part, and the scheduler
        # would sit on it forever instead of failing loudly.
        for t in range(lc.NTRIAL):
            if not lc.window_exists(('clean_rt',), geom['s0'], geom['sb0'], t):
                miss += 1
    return miss


def gpu_free_mib(dev: int) -> int:
    out = subprocess.run(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits',
         '-i', str(dev)], capture_output=True, text=True).stdout.strip()
    try:
        return int(out.split('\n')[0])
    except (ValueError, IndexError):
        return 0


def pick_device(running: dict[int, int]) -> int:
    """Choose the least-loaded GPU with capacity (per_gpu cap + memory guard)."""
    best, bestscore = None, None
    for dev in DEVICES:
        cnt = running.get(dev, 0)
        free = gpu_free_mib(dev)
        if cnt >= per_gpu or free < MEM_GUARD:
            continue
        # score: prefer fewer running, then more free memory
        score = (cnt, -free)
        if best is None or score < bestscore:
            best, bestscore = dev, score
    return best if best is not None else -1


def launch(part: int, dev: int) -> subprocess.Popen:
    log = open(LOGDIR / f'dep_grid_p{part}.log', 'a')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(dev))
    cmd = [sys.executable, 'emotion_libeer/run_artifact_split.py', 'run',
           '--dataset', DATASET, '--paradigm', 'dep', '--split', str(part),
           '--classifiers', *CLASSIFIERS, '--gpu', '0',
           '--out-root', str(RESULT_ROOT)]
    if only_frozen:
        cmd.append('--only-frozen')
    print(f'[{stamp()}] launch dep_{part} on GPU{dev}', flush=True)
    return subprocess.Popen(cmd, cwd=str(HERE.parent), env=env,
                            stdout=log, stderr=subprocess.STDOUT)


def stamp() -> str:
    return datetime.now().strftime('%H:%M:%S')


def main():
    global per_gpu, RESULT_ROOT, DATASET, CLASSIFIERS, only_frozen
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['seed', 'seediv'], default='seed')
    p.add_argument('--per-gpu', type=int, default=2)
    p.add_argument('--only-frozen', action='store_true',
                   help='train/evaluate only the frozen_clean protocol.  This '
                        'is the waveform arm\'s first grid wave (A1/A2/A3 all '
                        'reference that protocol).  The scope is recorded in '
                        'each manifest, so a later full-protocol run still '
                        'trains the rest instead of skipping the split.')
    p.add_argument('--classifiers', nargs='+', choices=list(lc.ALL_CLASSIFIERS),
                   default=list(lc.CLASSIFIERS),
                   help="which arms this grid trains.  Defaults to the DE arm, "
                        "i.e. the published grid's behaviour; the raw-waveform "
                        "arm additionally requires the emotion_waveforms_v1* "
                        "cache to be materialized (see missing_count).")
    p.add_argument('--out-root', default=None)
    a = p.parse_args()
    per_gpu = a.per_gpu
    only_frozen = bool(a.only_frozen)
    CLASSIFIERS = list(a.classifiers)
    lc.set_dataset(a.dataset)
    DATASET = a.dataset
    RESULT_ROOT = Path(a.out_root) if a.out_root else ras.DATASET_ROOT[a.dataset]
    LOGDIR.mkdir(exist_ok=True)

    pending = [pt for pt in parts_all() if pt != 1 and not split_complete(pt)]
    print(f'[{stamp()}] scheduler start: pending dep splits = {len(pending)} '
          f'(split 1 pilot done; {DEVICES=} per_gpu={per_gpu})', flush=True)
    running = {}                        # Popen -> (part, dev)
    fails = {}                          # part -> consecutive non-complete exits
    last_ready_report = 0.0

    while pending or running:
        # 1) reap finished subprocesses
        for proc in list(running):
            rc = proc.poll()
            if rc is None:
                continue
            part, dev = running.pop(proc)
            if split_complete(part):
                print(f'[{stamp()}] dep_{part} COMPLETE on GPU{dev} '
                      f'(rc={rc})', flush=True)
                fails.pop(part, None)
            else:
                fails[part] = fails.get(part, 0) + 1
                if fails[part] <= 3:
                    print(f'[{stamp()}] dep_{part} exited rc={rc} without '
                          f'complete (fails={fails[part]}); re-queue',
                          flush=True)
                    if part not in pending:
                        pending.append(part)
                else:
                    print(f'[{stamp()}] dep_{part} giving up after '
                          f'{fails[part]} fails -- manual check', flush=True)

        # 2) dispatch as slots free up
        from collections import Counter
        while len(running) < per_gpu * len(DEVICES) and pending:
            ready = [pt for pt in pending if missing_count(pt) == 0]
            if not ready:
                break
            devcnt = Counter(dev for _, dev in running.values())
            dev = pick_device(dict(devcnt))
            if dev < 0:
                break
            part = min(ready)                       # lowest part first
            pending.remove(part)
            running[launch(part, dev)] = (part, dev)

        # 3) wait then re-check feature readiness (grows as prep finishes)
        now = time.time()
        if now - last_ready_report > 120:
            nready = sum(1 for pt in pending if missing_count(pt) == 0)
            print(f'[{stamp()}] status: running={len(running)} '
                  f'pending={len(pending)} ready_now={nready} '
                  f'fails={fails}', flush=True)
            last_ready_report = now
        time.sleep(POLL_S)

    print(f'[{stamp()}] scheduler DONE (no pending splits left)', flush=True)


if __name__ == '__main__':
    main()
