#!/usr/bin/env python3
"""Staged, unattended SEED-IV denoising-artifact pipeline.

Drives the SEED-IV artifact (results_seediv_artifact5) end to end after the
prerequisites free the GPUs (GPU0 is another user's -> GPUs 1/2/3 only):

  0. WAIT  until (a) all three SEED indep seeds are complete (they currently
     own GPUs 1-3) and (b) the SEED-IV clean+noisy CPU prep has finished
     (background task logs to logs_artifact/seediv_cpu_prep.log).
  1. DENOISE-DEP   materialise the denoised features the dep-45 grid consumes
     (union of per-split plan needs, split across GPUs 1/2/3).  Resume-safe:
     every feature already on disk is skipped (feature_exists).
  2. DEP-GRID      run emotion_libeer/roll_dep_grid.py --dataset seediv until
     all 45 dep manifests are 'complete' (re-launch on abnormal exit).
  3. DENOISE-INDEP materialise the denoised features the indep-seed grid needs
     (session-1 trials only; skips whatever dep prep already produced).
  4. INDEP-GRID    run emotion_libeer/run_indep_seeds.py --dataset seediv until
     seeds 2024/2025/2026 are complete.
  5. ANALYZE       analyze_artifact.py --dataset seediv -> paper CSVs.

Every stage is idempotent/resume-safe and logs transitions to
logs_artifact/seediv_pipeline.log.  Exit code is non-zero if any stage fails
after retries, so the caller notices.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import libeer_common as lc               # noqa: E402
import run_artifact_split as ras         # noqa: E402

SEED_ART = ROOT / 'results_emotion_artifact5'
SEEDIV_ART = ROOT / 'results_seediv_artifact5'
CPU_LOG = ROOT / 'logs_artifact' / 'seediv_cpu_prep.log'
LOG = ROOT / 'logs_artifact' / 'seediv_pipeline.log'
DEVICES = (1, 2, 3)
POLL = 45
DENOISE_WORKERS = 2                      # prep workers per GPU process


def stamp() -> str:
    return datetime.now().strftime('%H:%M:%S')


def log(msg: str):
    line = f'[{stamp()}] {msg}'
    print(line, flush=True)
    with LOG.open('a') as f:
        f.write(line + '\n')


def manifest_status(root: Path, paradigm: str, split: str) -> str:
    p = root / paradigm / split / 'manifest.json'
    if not p.exists():
        return 'missing'
    try:
        return json.loads(p.read_text()).get('status', '?')
    except json.JSONDecodeError:
        return 'corrupt'


def seed_indep_done() -> bool:
    return all(manifest_status(SEED_ART, 'indep', f'indep_{s}') == 'complete'
               for s in (2024, 2025, 2026))


def cpu_prep_done() -> bool:
    if not CPU_LOG.exists():
        return False
    return '=== NOISY DONE ===' in CPU_LOG.read_text()


def gpu_free_mib(dev: int) -> int:
    out = subprocess.run(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits',
         '-i', str(dev)], capture_output=True, text=True).stdout.strip()
    try:
        return int(out.split('\n')[0])
    except (ValueError, IndexError):
        return 0


def wait(fn, what: str, timeout_s: float = 60 * 60 * 30):
    t0 = time.time()
    while not fn():
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f'timed out waiting for {what}')
        time.sleep(POLL)
        log(f'waiting: {what} (elapsed {(time.time() - t0) / 60:.0f} min) '
            f'gpu_free={[gpu_free_mib(d) for d in DEVICES]}')


def plan_needs(paradigm: str, split) -> list[dict]:
    """Denoised-only needs of one split (skips noisy records)."""
    geom = ras.geom_for(paradigm, split)
    with contextlib.redirect_stdout(sys.stderr):
        needs = ras.split_needs(geom, ras.CLASSIFIERS)
    out = [r for r in needs if r['kind'] == 'denoised']
    # drop already-cached features (resume-safe)
    fresh = []
    for r in out:
        cond = ('denoised', r['denoiser'], r['noise'], float(r['snr']))
        if not lc.feature_exists(cond, r['session0'], r['subject0'],
                                 r['trial0']):
            fresh.append(r)
    return fresh


def union_dep_denoise_needs() -> list[dict]:
    out = []
    for part in range(1, 46):
        out += plan_needs('dep', part)
    log(f'dep union denoised needs (uncached): {len(out)}')
    return out


def union_indep_denoise_needs() -> list[dict]:
    out = []
    for seed in (2024, 2025, 2026):
        out += plan_needs('indep', seed)
    log(f'indep union denoised needs (uncached): {len(out)}')
    return out


def run_prep(records: list[dict], tag: str) -> bool:
    """Materialise denoised features of `records` across DEVICES.

    Spawns one prepare process per GPU (--needs chunk); each process is
    resume-safe.  A failed process is re-run up to 2 extra times on its chunk
    (remaining records shrink because features already written are skipped).
    """
    if not records:
        log(f'[{tag}] no denoised needs -- nothing to prep')
        return True
    # partition into balanced chunks by record count (trial-grouped later in
    # the worker: grouping happens per file inside run_needs)
    chunks = {d: [] for d in DEVICES}
    for i, r in enumerate(records):
        chunks[DEVICES[i % len(DEVICES)]].append(r)
    for d, recs in chunks.items():
        (ROOT / 'logs_artifact').mkdir(exist_ok=True)
        p = ROOT / 'logs_artifact' / f'seediv_prep_{tag}_g{d}.json'
        p.write_text(json.dumps(recs))
    results = {}
    for attempt in range(3):
        # launch every not-yet-done GPU prep concurrently, then wait on all
        pending = {}
        for d in DEVICES:
            if results.get(d) is True:
                continue
            p = ROOT / 'logs_artifact' / f'seediv_prep_{tag}_g{d}.json'
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(d))
            fl = open(ROOT / 'logs_artifact' /
                      f'seediv_prep_{tag}_g{d}.log', 'a')
            cmd = [sys.executable,
                   'emotion_libeer/prepare_denoised_features.py',
                   '--dataset', 'seediv', '--needs', str(p),
                   '--workers', str(DENOISE_WORKERS), '--device', 'cuda:0']
            log(f'[{tag}] prep g{d} attempt {attempt + 1} start '
                f'({len(recs_for(p))} records)')
            proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env,
                                    stdout=fl, stderr=subprocess.STDOUT)
            pending[d] = (proc, fl)
        for d, (proc, fl) in pending.items():
            rc = proc.wait()
            fl.close()
            if rc == 0:
                results[d] = True
            else:
                log(f'[{tag}] prep g{d} rc={rc} (retry)')
    ok = all(results.get(d) is True for d in DEVICES)
    log(f'[{tag}] prep done ok={ok}')
    return ok


def recs_for(p: Path) -> list:
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, FileNotFoundError):
        return []


def run_until(pyargs: list[str], done_fn, what: str, retries: int = 3) -> bool:
    fl = open(ROOT / 'logs_artifact' / f'seediv_{what.replace(" ", "_")}.log', 'a')
    for attempt in range(1, retries + 1):
        if done_fn():
            log(f'[{what}] already satisfied (attempt {attempt})')
            fl.close()
            return True
        log(f'[{what}] launch attempt {attempt}: {pyargs}')
        rc = subprocess.run([sys.executable] + pyargs, cwd=str(ROOT),
                            stdout=fl, stderr=subprocess.STDOUT).returncode
        if done_fn():
            log(f'[{what}] DONE (attempt {attempt}, rc={rc})')
            fl.close()
            return True
        log(f'[{what}] attempt {attempt} rc={rc} but not done -- retry')
        time.sleep(30)
    fl.close()
    return done_fn()


def dep_done() -> bool:
    return sum(1 for p in range(1, 46)
               if manifest_status(SEEDIV_ART, 'dep', f'dep_{p}') == 'complete') == 45


def indep_done() -> bool:
    return all(manifest_status(SEEDIV_ART, 'indep', f'indep_{s}') == 'complete'
               for s in (2024, 2025, 2026))


def main():
    LOG.parent.mkdir(exist_ok=True)
    lc.set_dataset('seediv')
    log('=== SEED-IV pipeline start ===')
    wait(seed_indep_done, 'SEED indep3 grids complete')
    wait(cpu_prep_done, 'SEED-IV CPU clean+noisy prep')

    # ---- dep denoise prep ----
    run_prep(union_dep_denoise_needs(), 'dep')

    # ---- dep grid ----
    run_until(['emotion_libeer/roll_dep_grid.py', '--dataset', 'seediv'],
              dep_done, 'dep-grid')
    if not dep_done():
        log('DEP GRID FAILED'); sys.exit(1)

    # ---- indep denoise prep + indep seeds ----
    run_prep(union_indep_denoise_needs(), 'indep')
    run_until(['emotion_libeer/run_indep_seeds.py', '--dataset', 'seediv'],
              indep_done, 'indep-grid')
    if not indep_done():
        log('INDEP GRID FAILED'); sys.exit(1)

    # ---- analyze ----
    rc = subprocess.run([sys.executable,
                         'emotion_libeer/analyze_artifact.py',
                         '--dataset', 'seediv'], cwd=str(ROOT)).returncode
    log(f'=== SEED-IV pipeline DONE (analyze rc={rc}) ===')
    sys.exit(0 if rc == 0 else 1)


if __name__ == '__main__':
    main()
