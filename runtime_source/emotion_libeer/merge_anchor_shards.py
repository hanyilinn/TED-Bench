#!/usr/bin/env python3
"""Merge a tag's ``summary_p{lo}_{hi}.json`` shards into its ``summary.json``.

`run_clean_anchor.py` writes a normalised ``summary.json`` for an unsharded run
but a range-named ``summary_p{lo}_{hi}.json`` for a shard, so that N concurrent
shards of one tag cannot truncate each other's results (see the comment at that
write site).  This turns the shards back into the single summary the analysis
layer expects -- ``analyze_artifact.py`` reads ``summary.json`` and never has to
know whether the tag was run in one process or twelve.

What it refuses to do, and why each check is here rather than left to the
caller:

  * **gaps / overlaps** -- a missing shard must be loud.  Merging what happens
    to exist would yield a summary whose ``part_ids`` skips parts, and
    ``analyze_artifact.py`` zips ``part_ids`` against ``per_round`` without
    checking coverage; the clean-anchor cross-check would then silently compare
    the wrong anchor part against a grid split and report a mismatch that looks
    like a real finding.
  * **config disagreement** -- shards of one tag must agree on everything except
    the part range.  Two shards differing in ``seed`` / ``epochs`` / ``clean_domain``
    mean a stale shard from an earlier configuration is sitting in the same
    directory, and concatenating them would average two different experiments.
  * **part identity** -- every claimed part must actually be present in the
    shard's own ``part_ids``, and its ``done.json`` marker must exist in
    ``p{part}/``.  A shard whose summary says 1..15 but whose training died at
    part 11 would otherwise be accepted at face value.

Refuses to overwrite an existing ``summary.json`` unless ``--force``: an
unsharded run already wrote the authoritative file, and a stray shard left over
from an experiment would replace it.

Usage:
  python3 emotion_libeer/merge_anchor_shards.py --out-name TSception_dep_anchor_clean
  python3 emotion_libeer/merge_anchor_shards.py --all-dep
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
RESULT_ROOT = ROOT / 'results_emotion_libeer'

# Fields that must be identical across a tag's shards.  Everything else in the
# summary describes the run as a whole (wall time, skip count) or the part set.
# 'first'/'last'/'partial'/'n_skipped'/'elapsed_s'/'part_ids'/'per_round'/
# 'n_rounds' are the per-shard fields and are deliberately excluded.
INVARIANT = ('model', 'paradigm', 'dataset', 'input_kind', 'clean_domain',
             'channel_order', 'window_samples', 'pack', 'setting',
             'model_variant', 'epochs', 'batch_size', 'lr', 'seed', 'sessions')


def shard_range(p: Path):
    """``summary_p3_12.json`` -> (3, 12).  Raises on a name we don't own."""
    body = p.stem[len('summary_p'):]
    lo, hi = body.split('_')
    return int(lo), int(hi)


def merge_tag(tag_dir: Path, force: bool = False, quiet: bool = False) -> bool:
    """Merge one tag.  Returns True when a summary.json is in place."""
    out = tag_dir / 'summary.json'
    shards = sorted(tag_dir.glob('summary_p*_*.json'))
    if out.exists() and not force:
        # A single-process run wrote it; nothing to merge and nothing to fix.
        if not quiet:
            print(f'[merge] {tag_dir.name}: summary.json already present '
                  f'({len(shards)} shard file(s) alongside) -- skipped')
        return True
    if not shards:
        if not quiet:
            print(f'[merge] {tag_dir.name}: no summary_p*.json -- nothing to do')
        return False

    metas = []
    for p in shards:
        try:
            lo, hi = shard_range(p)
        except ValueError:
            print(f'[merge] {tag_dir.name}: unparsable shard name {p.name}',
                  file=sys.stderr)
            return False
        metas.append((lo, hi, json.loads(p.read_text()), p))

    # ---- config agreement -------------------------------------------------
    ref = metas[0][2]
    for lo, hi, m, p in metas[1:]:
        bad = [k for k in INVARIANT if m.get(k) != ref.get(k)]
        if bad:
            print(f'[merge] {tag_dir.name}: {p.name} disagrees with '
                  f'{metas[0][3].name} on {bad} '
                  f'({[ (ref.get(k), m.get(k)) for k in bad ]}) -- refusing to '
                  f'merge two different configurations', file=sys.stderr)
            return False

    # ---- coverage ---------------------------------------------------------
    metas.sort(key=lambda t: t[0])
    expected = 1
    for lo, hi, m, p in metas:
        if lo != expected:
            print(f'[merge] {tag_dir.name}: coverage gap -- expected a shard '
                  f'starting at part {expected}, found {lo} ({p.name}).  Run the '
                  f'missing range, do not merge.', file=sys.stderr)
            return False
        if hi < lo:
            print(f'[merge] {tag_dir.name}: {p.name} has last < first',
                  file=sys.stderr)
            return False
        expected = hi + 1

    # ---- part identity + markers -----------------------------------------
    part_ids, per_round, elapsed, skipped = [], [], 0.0, 0
    for lo, hi, m, p in metas:
        ids = m.get('part_ids', [])
        if ids != list(range(lo, hi + 1)):
            print(f'[merge] {tag_dir.name}: {p.name} claims parts '
                  f'{ids} but its name says {lo}..{hi}', file=sys.stderr)
            return False
        for pid, metric in zip(ids, m.get('per_round', [])):
            marker = part_marker(tag_dir, m, pid)
            if marker is None:
                print(f'[merge] {tag_dir.name}: part {pid} has no done.json '
                      f'marker under {marker_dir_hint(tag_dir, m)} -- the shard '
                      f'summary is ahead of what was actually trained',
                      file=sys.stderr)
                return False
            if marker.get('metric') != metric:
                print(f'[merge] {tag_dir.name}: part {pid} metric in '
                      f'{p.name} ({metric}) disagrees with its done.json '
                      f'({marker.get("metric")})', file=sys.stderr)
                return False
        part_ids.extend(ids)
        per_round.extend(m.get('per_round', []))
        elapsed += m.get('elapsed_s', 0.0)
        skipped += m.get('n_skipped', 0)

    if part_ids[0] != 1:
        # Only a warning: this file has no way to know a tag's total part count
        # (it is a property of the setting, not of the summary).  But a merge
        # that does not start at part 1 is the shape of a half-built tag, so say
        # so rather than let analyze_artifact quietly compare a partial anchor.
        print(f'[merge] {tag_dir.name}: WARNING merged coverage starts at part '
              f'{part_ids[0]}, not 1', file=sys.stderr)

    merged = dict(ref)
    merged.update({
        'first': part_ids[0],
        'last': part_ids[-1],
        'partial': False,
        'n_skipped': skipped,
        'n_rounds': len(part_ids),
        'part_ids': part_ids,
        'per_round': per_round,
        'elapsed_s': elapsed,
        'merged_from_shards': [p.name for _, _, _, p in metas],
    })
    out.write_text(json.dumps(merged, indent=2))
    if not quiet:
        print(f'[merge] {tag_dir.name}: {len(metas)} shards -> summary.json '
              f'parts {part_ids[0]}..{part_ids[-1]} (n={len(part_ids)}, '
              f'{skipped} resumed, {elapsed/3600:.2f} h summed wall)')
    return True


def part_base(tag_dir: Path, meta: dict) -> Path:
    return tag_dir / meta['model'] / meta['setting']


def part_marker(tag_dir: Path, meta: dict, pid: int):
    p = part_base(tag_dir, meta) / f'p{pid}' / 'done.json'
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None


def marker_dir_hint(tag_dir: Path, meta: dict) -> str:
    return str(part_base(tag_dir, meta) / 'p<part>')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out-name', nargs='+', default=None,
                    help='tag directory name(s) under results_emotion_libeer/')
    ap.add_argument('--all', action='store_true',
                    help='every tag directory that has summary_p*.json')
    ap.add_argument('--force', action='store_true',
                    help='overwrite an existing summary.json')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()

    if a.all:
        tags = sorted(p.parent for p in RESULT_ROOT.glob('*/summary_p*_*.json'))
    elif a.out_name:
        tags = [RESULT_ROOT / n for n in a.out_name]
    else:
        ap.error('give --out-name or --all')

    ok = True
    for t in tags:
        if not t.is_dir():
            print(f'[merge] {t} is not a directory', file=sys.stderr)
            ok = False
            continue
        ok &= merge_tag(t, force=a.force, quiet=a.quiet)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
