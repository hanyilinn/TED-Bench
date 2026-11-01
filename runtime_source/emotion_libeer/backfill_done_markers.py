#!/usr/bin/env python3
"""Reconstruct ``done.json`` part markers for anchor runs that predate them.

``run_clean_anchor.py`` writes ``p{part}/done.json`` after each part finishes,
which is what makes a run shardable and resumable.  Runs started before that
marker existed (or resumed from a ``summary.json`` written by an unsharded run)
have the metrics but not the markers, so a scheduler would recompute their
finished parts from scratch -- minutes of GPU time each.

Recovering the metrics is not guesswork: both sources record exactly what the
marker holds, and both were produced by the same call whose return value the
marker stores.

  * ``summary.json`` -- authoritative when present and ``partial`` is false:
    ``zip(part_ids, per_round)`` is that run's per-part metrics.
  * the run's log -- ``[round] part N/M done in Xs -> {'acc': ...}`` printed
    immediately after ``training.train`` returned, i.e. the same value.

Markers are only ever created, never overwritten (use ``--force`` to refresh),
so this can be run at any time including while a run is in flight.

Usage:
  python3 emotion_libeer/backfill_done_markers.py --tag TSception_dep_anchor_clean \
      --log /tmp/wave_smoke/stage2/TSception_dep_anchor_clean.log
  python3 emotion_libeer/backfill_done_markers.py --all --logdir /tmp/wave_smoke/stage2
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
RESULT_ROOT = ROOT / 'results_emotion_libeer'

# `[round] part 7/45 done in 181.4s -> {'acc': 0.55, 'macro-f1': 0.49}`
ROUND_RE = re.compile(
    r'^\[round\] part (\d+)/(\d+) done in ([\d.]+)s -> (\{.*\})\s*$')


def part_base(tag_dir: Path):
    """(model, setting) subdirs of a tag dir -- both well-known names."""
    models = [p for p in tag_dir.iterdir() if p.is_dir()]
    if len(models) != 1:
        raise SystemExit(f'{tag_dir}: expected exactly one model subdir, '
                         f'found {[p.name for p in models]}')
    settings = [p for p in models[0].iterdir() if p.is_dir()]
    if len(settings) != 1:
        raise SystemExit(f'{models[0]}: expected exactly one setting subdir, '
                         f'found {[p.name for p in settings]}')
    return settings[0]


def from_summary(tag_dir: Path):
    p = tag_dir / 'summary.json'
    if not p.exists():
        return {}
    m = json.loads(p.read_text())
    if m.get('partial'):
        return {}
    ids = m.get('part_ids', [])
    rounds = m.get('per_round', [])
    if len(ids) != len(rounds):
        return {}
    return {i: r for i, r in zip(ids, rounds)}


def from_log(path: Path):
    if not path or not path.exists():
        return {}
    out = {}
    for line in path.read_text(errors='replace').splitlines():
        mt = ROUND_RE.match(line.strip())
        if not mt:
            continue
        try:
            metric = ast.literal_eval(mt.group(4))
        except (ValueError, SyntaxError):
            continue
        if not isinstance(metric, dict):
            continue
        out[int(mt.group(1))] = {'metric': metric,
                                 'elapsed_s': float(mt.group(3))}
    return out


def backfill(tag_dir: Path, log: Path | None, force: bool, quiet: bool) -> int:
    base = part_base(tag_dir)
    summ = from_summary(tag_dir)
    logged = from_log(log) if log else {}
    n = 0
    # Summary first: it is the run's own record.  The log fills parts the
    # summary does not cover (a run still in flight has no summary.json).
    for pid in sorted(set(summ) | set(logged)):
        d = base / f'p{pid}'
        if not d.is_dir():
            continue
        marker = d / 'done.json'
        if marker.exists() and not force:
            continue
        if pid in summ:
            metric, elapsed = summ[pid], None
        else:
            metric, elapsed = logged[pid]['metric'], logged[pid]['elapsed_s']
        rec = {'part': pid, 'metric': metric, 'source': 'backfill'}
        if elapsed is not None:
            rec['elapsed_s'] = elapsed
        marker.write_text(json.dumps(rec, indent=2))
        n += 1
    if not quiet:
        print(f'[backfill] {tag_dir.name}: wrote {n} marker(s) '
              f'(summary={len(summ)} log={len(logged)} parts)')
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', nargs='+', default=None)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--logdir', default=None,
                    help='directory holding <tag>.log files')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()

    if a.all:
        tags = [p for p in sorted(RESULT_ROOT.glob('*anchor*')) if p.is_dir()]
    elif a.tag:
        tags = [RESULT_ROOT / t for t in a.tag]
    else:
        ap.error('give --tag or --all')

    total = 0
    for t in tags:
        if not t.is_dir():
            print(f'[backfill] {t} is not a directory', file=sys.stderr)
            continue
        log = Path(a.logdir) / f'{t.name}.log' if a.logdir else None
        try:
            total += backfill(t, log, a.force, a.quiet)
        except SystemExit as e:
            print(f'[backfill] {t}: {e}', file=sys.stderr)
    print(f'[backfill] total {total} marker(s)')


if __name__ == '__main__':
    main()
