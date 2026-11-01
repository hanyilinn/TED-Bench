#!/usr/bin/env python3
"""Run the clean-baseline anchors as many concurrent part-shards.

Why this exists
---------------
One process per (classifier, dataset, clean domain) tag leaves most of the box
idle, and the tags are wildly unequal: a DeepConvNet SEED part is ~180 s, a
TSception SEED part is ~420 s, and there are six tags to finish.  Run serially
that is ~24 h of wall clock with one GPU busy and the rest of the machine
waiting.

The obvious fix -- one process per GPU -- does not help either, because this
workload is **not GPU-compute-bound**: the models are small (22k-172k params)
and the observed throughput (~50 it/s on a (16,62,200) batch) is dominated by
per-batch Python/DataLoader/optimiser overhead, i.e. by CPU.  What actually
limits concurrency is a third resource, and it is the binding one:

  **RAM.**  `run_clean_anchor` loads the whole 3x15xNTRIAL container before
  merging it into parts, which for the raw-waveform arm is the entire dataset
  in float: measured 8.4 GB RSS for SEED `clean` (float32) and 4.9 GB for SEED
  `clean_rt` (float16).  Ten concurrent processes would need ~70 GB on a 125 GB
  box that is already swapping.

So this scheduler admits work against a **memory budget**, not a GPU count, and
takes the part count as the unit of parallelism.

Sharding is safe
----------------
`run_clean_anchor` writes each part's checkpoint under `p{part}/` and, since
this change, records `done.json` there; the result *tag* directory carries no
part index, so two shards of one tag would otherwise share `checkpoint-best`
and read each other's weights back as their own metric.  With the per-part
subdir and the range-named summary file, shards of a single tag are independent.

Every shard's parts are a contiguous range of the tag's missing parts, so
`part_ids` stays ordered and `merge_anchor_shards.py` can reassemble a
`summary.json` that is indistinguishable from an unsharded run's.

Usage:
  python3 emotion_libeer/shard_anchor.py --gpus 0 1 \\
      --job DeepConvNet seed clean_rt --job TSception seed clean \\
      --job TSception seediv clean --job TSception seediv clean_rt \\
      --job DeepConvNet seediv clean_rt --job TSception seed clean_rt
  python3 emotion_libeer/shard_anchor.py --gpus 0 1 --remaining-all
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
RESULT_ROOT = ROOT / 'results_emotion_libeer'
N_PARTS_DEP = 45

# Measured RSS of one process, holding the whole 3x15xNTRIAL container in memory.
#
# What is budgeted here is the **load-time peak**, not the steady state, and the
# two differ by a lot: a running `seediv clean_rt` worker measures 4.89 GB RSS,
# but `merge_to_part` builds the per-part lists and then stacks them, so a
# process that is *starting* transiently holds more than one copy.  Budgeting
# the steady-state number would admit ~40% more jobs and then OOM the moment
# several of them load at once -- on a box whose swap is already fully consumed,
# which turns an over-admission into a killed worker rather than into slowdown.
# So these stay at the peak.  (Measured 2026-09-14 with 7 concurrent workers:
# 4.89 GB steady on seediv/clean_rt, i.e. the f16 container is 1080 x ~222 x 62
# x 200 x 2 bytes; SEED's 675 trials make its f16 container ~1.6x smaller again,
# and f32 doubles the array term.  The fixed interpreter/torch/CUDA overhead is
# ~1 GB and does not scale.)
RSS_GB = {
    ('seed', 'clean'): 9.0,
    ('seed', 'clean_rt'): 5.5,
    ('seediv', 'clean'): 14.0,
    ('seediv', 'clean_rt'): 8.0,
}


class Job:
    def __init__(self, model: str, dataset: str, domain: str):
        self.model, self.dataset, self.domain = model, dataset, domain
        pre = 'seediv_' if dataset == 'seediv' else ''
        self.tag = f'{model}_{pre}dep_anchor_{domain}'
        self.dir = RESULT_ROOT / self.tag
        self.rss_gb = RSS_GB[(dataset, domain)]

    def part_base(self):
        return self.dir / self.model / f'{self.dataset}_sub_dependent_train_val_test_setting'

    def done_parts(self) -> set:
        base = self.part_base()
        if not base.is_dir():
            return set()
        return {int(p.name[1:]) for p in base.glob('p[0-9]*')
                if (p / 'done.json').exists()}

    def missing(self):
        return [p for p in range(1, N_PARTS_DEP + 1) if p not in self.done_parts()]

    def is_complete(self):
        return (self.dir / 'summary.json').exists()

    def chunks(self, size: int):
        """Contiguous ranges over the *missing* parts.

        Contiguous-by-tag rather than a global pool of loose parts so a shard
        stays one `--first/--last` call and its range names its summary file.
        """
        out, run = [], []
        for p in self.missing():
            if run and p != run[-1] + 1:
                out.append(run)
                run = []
            run.append(p)
            if len(run) == size:
                out.append(run)
                run = []
        if run:
            out.append(run)
        return out

    def sec_per_part(self) -> float:
        """Measured mean part time for this tag, from its own done markers.

        Read from the markers rather than a hard-coded table because the two
        models differ by 2.3x and the datasets differ again, and the scheduler
        uses this only to order the queue (longest remaining first).  Falls back
        to a per-model constant for a tag with no finished parts yet.
        """
        base = self.part_base()
        vals = []
        if base.is_dir():
            for p in base.glob('p[0-9]*/done.json'):
                try:
                    v = json.loads(p.read_text()).get('elapsed_s')
                except (json.JSONDecodeError, OSError):
                    continue
                if v:
                    vals.append(float(v))
        if vals:
            return sum(vals) / len(vals)
        return 200.0 if self.model == 'DeepConvNet' else 430.0

    def est_remaining_s(self) -> float:
        return self.sec_per_part() * len(self.missing())


def launch(job: Job, lo: int, hi: int, gpu: str, logdir: Path):
    logdir.mkdir(parents=True, exist_ok=True)
    log = logdir / f'{job.tag}_p{lo}_{hi}.log'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = [sys.executable, 'emotion_libeer/run_clean_anchor.py',
           '--model', job.model, '--paradigm', 'dep', '--dataset', job.dataset,
           '--clean-domain', job.domain, '--out-name', job.tag,
           '--first', str(lo), '--last', str(hi)]
    fh = log.open('w')
    print(f'[shard] gpu{gpu} {job.tag} parts {lo}..{hi} (rss~{job.rss_gb}G) '
          f'-> {log.name}', flush=True)
    return subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=fh,
                            stderr=subprocess.STDOUT), fh


def shard_ranges(job: Job):
    """Part ranges already covered by a shard summary file on disk."""
    out = []
    for p in job.dir.glob('summary_p*_*.json'):
        try:
            lo, hi = p.stem[len('summary_p'):].split('_')
            out.append((int(lo), int(hi)))
        except ValueError:
            continue
    return out


def seal(job: Job, gpu: str, logdir: Path):
    """Emit no-op shards over parts that have a ``done.json`` but no shard summary.

    This is the half-sharded tag: parts finished by an unsharded run (or by a run
    whose markers were reconstructed by ``backfill_done_markers.py``) have their
    metrics on disk but no ``summary_p*.json`` covering them, so
    ``merge_anchor_shards`` sees a coverage gap and refuses -- correctly, since it
    must not guess.  Nothing needs to be recomputed to fix it: a shard over those
    parts skips every one of them (see the skip branch in ``run_clean_anchor``)
    and writes the missing range file, at the cost of one container load.
    """
    if job.is_complete():
        # A tag run before sharding existed has done markers for every part and
        # no shard files, but its summary.json is already there -- sealing would
        # be 45 no-op container loads to enable a merge that has already
        # happened.  Sealing is only ever a means to a merge.
        return True
    covered = set()
    for lo, hi in shard_ranges(job):
        covered |= set(range(lo, hi + 1))
    need = sorted(job.done_parts() - covered)
    if not need:
        return True
    runs, run = [], []
    for p in need:
        if run and p != run[-1] + 1:
            runs.append(run)
            run = []
        run.append(p)
    runs.append(run)
    print(f'[seal] {job.tag}: parts {need[0]}..{need[-1]} have metrics but no '
          f'shard summary -> {len(runs)} no-op shard(s)', flush=True)
    for r in runs:
        if launch(job, r[0], r[-1], gpu, logdir)[0].wait() != 0:
            print(f'[seal] {job.tag} {r[0]}..{r[-1]} FAILED', file=sys.stderr)
            return False
    return True


def merge(tag: str, quiet: bool = False):
    r = subprocess.run([sys.executable, 'emotion_libeer/merge_anchor_shards.py',
                        '--out-name', tag] + (['--quiet'] if quiet else []),
                       cwd=str(ROOT), capture_output=True, text=True)
    if r.returncode != 0:
        print(f'[shard] MERGE FAILED for {tag}:\n{r.stdout}{r.stderr}',
              file=sys.stderr)
    elif r.stdout.strip() and not quiet:
        print(r.stdout.strip(), flush=True)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--job', nargs=3, action='append', metavar=('MODEL', 'DATASET', 'DOMAIN'),
                    default=None, help='repeatable')
    ap.add_argument('--remaining-all', action='store_true',
                    help='every (wave model, dataset, clean domain) tag that is '
                         'not yet complete')
    ap.add_argument('--gpus', nargs='+', default=['0', '1'])
    ap.add_argument('--workers', type=int, default=8,
                    help='hard cap on concurrent processes')
    ap.add_argument('--mem-budget-gb', type=float, default=40.0,
                    help='sum of estimated RSS the scheduler will admit')
    ap.add_argument('--chunk', type=int, default=4)
    ap.add_argument('--retries', type=int, default=1)
    ap.add_argument('--logdir', default='/tmp/wave_smoke/sharded')
    ap.add_argument('--no-merge', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    if a.remaining_all:
        specs = [(m, ds, dom) for m in ('DeepConvNet', 'TSception')
                 for ds in ('seed', 'seediv')
                 for dom in ('clean', 'clean_rt')]
    elif a.job:
        specs = [tuple(j) for j in a.job]
    else:
        ap.error('give --job or --remaining-all')

    jobs = [Job(*s) for s in specs]
    for j in jobs:
        j.dir.mkdir(parents=True, exist_ok=True)

    if a.remaining_all:
        jobs = [j for j in jobs if not j.is_complete()]

    # Longest-remaining-processing-time first.  With a memory budget that lets
    # ~5 of ~6 tags run at once, the schedule is essentially decided by which
    # job starts first, and starting the *shortest* one would leave the 5-hour
    # TSception tags all queued behind it.  Ordering the queue by descending
    # estimated remaining cost (and admitting the first item that fits) makes
    # the long tags start immediately and the short DeepConvNet ones fill the
    # leftover memory -- the classic LPT makespan heuristic, applied here with
    # cost measured from each tag's own finished parts.
    jobs.sort(key=lambda j: -j.est_remaining_s())
    queue = []
    for j in jobs:
        miss = j.missing()
        cs = j.chunks(a.chunk)
        print(f'[plan] {j.tag}: {len(miss)} part(s) missing '
              f'({miss[0] if miss else "-"}..{miss[-1] if miss else "-"}) '
              f'-> {len(cs)} chunk(s), rss~{j.rss_gb}G, '
              f'~{j.est_remaining_s()/3600:.2f} h of work '
              f'({j.sec_per_part():.0f} s/part measured)', flush=True)
        queue.extend((j, c[0], c[-1]) for c in cs)

    if a.dry_run:
        for j, lo, hi in queue:
            print(f'[dry] {j.tag} {lo}..{hi}')
        return

    logdir = Path(a.logdir)
    gpus = list(a.gpus)
    running = []          # (Popen, fh, job, lo, hi, gpu, t0, attempt)
    failed = []
    launcher = 0
    merged = set()

    def free_mem():
        return sum(r[2].rss_gb for r in running)

    while queue or running:
        # ---- admit ------------------------------------------------------
        # Scan for the first item that FITS rather than always taking the head:
        # the tags have different memory footprints (a SEED-IV float32 clean job
        # needs ~14 GB, a SEED float16 one ~5.5 GB), so strict FIFO would leave
        # the budget half-used whenever a big job is at the head of the queue.
        while len(running) < a.workers:
            pick = next((i for i, (j, _, _) in enumerate(queue)
                         if free_mem() + j.rss_gb <= a.mem_budget_gb), None)
            if pick is None:
                break
            j, lo, hi = queue.pop(pick)
            if not j.missing():
                continue
            gpu = gpus[launcher % len(gpus)]
            launcher += 1
            p, fh = launch(j, lo, hi, gpu, logdir)
            running.append((p, fh, j, lo, hi, gpu, time.time(), 0))

        if not running:
            # Budget too small for even the smallest job -- do not spin.
            print(f'[shard] queue blocked: {len(queue)} item(s) left but '
                  f'--mem-budget-gb={a.mem_budget_gb} admits nothing '
                  f'(smallest needs {min(q[0].rss_gb for q in queue)}G, '
                  f'{len(running)} running)', file=sys.stderr)
            break

        time.sleep(5)
        for rec in list(running):
            p, fh, j, lo, hi, gpu, t0, att = rec
            if p.poll() is None:
                continue
            running.remove(rec)
            fh.close()
            dt = time.time() - t0
            if p.returncode == 0:
                print(f'[shard] OK   gpu{gpu} {j.tag} {lo}..{hi} '
                      f'{dt/60:.1f} min', flush=True)
            else:
                print(f'[shard] FAIL gpu{gpu} {j.tag} {lo}..{hi} rc={p.returncode} '
                      f'{dt/60:.1f} min -> {logdir.name}/{j.tag}_p{lo}_{hi}.log',
                      file=sys.stderr)
                if att < a.retries:
                    queue.append((j, lo, hi))
                    print(f'[shard] requeueing {j.tag} {lo}..{hi} '
                          f'(attempt {att + 2})', flush=True)
                else:
                    failed.append((j.tag, lo, hi))
            if not a.no_merge and not j.missing():
                if seal(j, gpus[0], logdir):
                    merge(j.tag)
                    merged.add(j.tag)

    print(f'[shard] queue drained; {len(failed)} chunk(s) failed', flush=True)
    if not a.no_merge:
        for j in jobs:
            if j.tag not in merged:
                if seal(j, gpus[0], logdir):
                    merge(j.tag, quiet=True)
            print(f'[shard] {j.tag}: '
                  f'{"COMPLETE" if j.is_complete() else "INCOMPLETE"} '
                  f'({N_PARTS_DEP - len(j.missing())}/{N_PARTS_DEP} parts)',
                  flush=True)
    for t, lo, hi in failed:
        print(f'[shard] FAILED {t} {lo}..{hi}', file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
