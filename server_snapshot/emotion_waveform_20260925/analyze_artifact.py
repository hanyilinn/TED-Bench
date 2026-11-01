#!/usr/bin/env python3
"""Aggregate an emotion denoising grid (SEED or SEED-IV) into analysis CSVs.

Reads ``results_emotion_artifact5/{dep,indep}/{split}/manifest.json`` (SEED) or
``results_seediv_artifact5/...`` (SEED-IV) and emits long + aggregated tables
under ``paper_baselines/emotion_artifact/`` (SEED) or
``paper_baselines/emotion_seediv_artifact/`` (SEED-IV):

  long_<paradigm>.csv     one row per (split, classifier, protocol, condition,
                          noise, snr, denoiser) with acc / macro-f1
  agg_<paradigm>.csv      mean +/- std over splits for each classifier /
                          protocol / test-condition column, plus a per-split
                          frozen_clean@clean copy (the recompute-domain clean
                          reference).
  clean_anchor_check.csv  frozen_clean@clean vs the independent dep-anchor
                          summaries (bit-exact expected where the anchor part
                          exists and the clean-feature domains coincide).

Tolerates missing splits (grid may be partially complete): every row that IS
present is emitted; aggregation uses whichever splits are complete.

By default this now writes to ``paper_baselines/emotion_artifact_wave/``
(``emotion_seediv_artifact_wave/``) and covers all four classifiers, i.e. the
DE arm (DGCNN / GCBNet) plus the raw-waveform arm (TSception / DeepConvNet).
The published ``emotion_artifact*/`` tables predate the wave arm; they are
still byte-reproducible with

  python3 emotion_libeer/analyze_artifact.py --classifiers DGCNN GCBNet \
      --out paper_baselines/emotion_artifact

Usage: python3 emotion_libeer/analyze_artifact.py [--dataset seed|seediv]
       [--classifiers ...] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
ANCHOR = ROOT / 'results_emotion_libeer'
CFG = {
    'seed':  dict(art=ROOT / 'results_emotion_artifact5',
                  # The raw-waveform arm writes to its OWN root.  A manifest is
                  # written from scratch, never merged, so the wave grid cannot
                  # share the DE root without deleting the published DGCNN/GCBNet
                  # cells; run_artifact_split refuses that outright.  Analysis
                  # therefore has to read the two arms from two places.
                  wave_art=ROOT / 'results_emotion_wave5',
                  out=ROOT / 'paper_baselines' / 'emotion_artifact',
                  wave_out=ROOT / 'paper_baselines' / 'emotion_artifact_wave',
                  anchor_tag=lambda clf: anchor_tag_for(clf, '')),
    'seediv': dict(art=ROOT / 'results_seediv_artifact5',
                   wave_art=ROOT / 'results_seediv_wave5',
                   out=ROOT / 'paper_baselines' / 'emotion_seediv_artifact',
                   wave_out=ROOT / 'paper_baselines'
                                / 'emotion_seediv_artifact_wave',
                   # recompute-domain clean anchor (run_clean_anchor.py
                   # --dataset seediv); official-feature Task-2 reproduce
                   # anchors stay under {clf}_seediv_dep (see emotion_seediv/)
                   anchor_tag=lambda clf: anchor_tag_for(clf, 'seediv_')),
}

def anchor_tag_for(clf: str, prefix: str) -> str:
    """The clean-anchor tag whose numbers the grid's ``frozen_clean@clean`` must
    reproduce for this classifier.

    The suffix is not cosmetic.  For the DE arm the grid's clean cell is trained
    on the DE cache's one and only clean condition, so it matches the `clean`
    anchor.  For the raw-waveform arm the grid trains and evaluates in the
    round-tripped domain (run_artifact_split's --clean-domain default is
    clean_rt, because every noisy/denoised cell is round-tripped too), so its
    clean cell matches the `clean_rt` anchor.  Comparing a wave cell against the
    `clean` anchor would show a ~13-15 pp "mismatch" that is just the round trip
    -- see emotion_libeer/wave_models/README.md.
    """
    suffix = '_rt' if clf in WAVE_CLFS else ''
    return f'{clf}_{prefix}dep_anchor_clean{suffix}'


DENOISERS = ('EEGDnet', 'EEGIFNet', 'SimpleCNN', 'ResCNN', 'CT_DCENet')
NOISES = ('EOG', 'EMG', 'ECG', 'motion')
SNRS = (-5.0, 0.0, 5.0)
CLFS = ('DGCNN', 'GCBNet')            # DE-feature arm
WAVE_CLFS = ('TSception', 'DeepConvNet')   # raw-waveform arm (see wave_models/)
ALL_CLFS = CLFS + WAVE_CLFS
PROTOCOLS = ('frozen_clean', 'noise_augmented')
SNR_TAG = {s: f'{s:+.0f}dB' for s in SNRS}


def cond_parse(key: str):
    """Split a manifest cell key into (kind, noise, snr, denoiser)."""
    if key == 'clean':
        return ('clean', None, None, None)
    if key.startswith('noisy_'):
        body = key[len('noisy_'):]
        noise, snr = body.rsplit('_', 1)
        return ('noisy', noise, float(snr.replace('dB', '')), None)
    if key.startswith('den_'):
        # denoiser names may contain underscores (CT_DCENet): parse from right
        body = key[len('den_'):]
        rest, snr = body.rsplit('_', 1)
        den, noise = rest.rsplit('_', 1)
        return ('denoised', noise, float(snr.replace('dB', '')), den)
    raise ValueError(key)


def load_split(art: Path, paradigm: str, split: str) -> dict | None:
    mp = art / paradigm / split / 'manifest.json'
    if not mp.exists():
        return None
    try:
        m = json.loads(mp.read_text())
    except json.JSONDecodeError:
        return None
    if m.get('status') != 'complete':
        return None
    return m


def split_list(art: Path, paradigm: str):
    d = art / paradigm
    if not d.is_dir():
        return []
    return sorted(p.name for p in d.glob('*') if p.is_dir()
                  and p.name.startswith('dep_' if paradigm == 'dep' else 'indep_'))


_SPLIT_CACHE: dict = {}


def load_split_cached(art: Path, paradigm: str, split: str):
    """`load_split`, memoised: the two arms live in two roots, so the same split
    is now loaded once per arm instead of once per (classifier, protocol) pass."""
    key = (str(art), paradigm, split)
    if key not in _SPLIT_CACHE:
        _SPLIT_CACHE[key] = load_split(art, paradigm, split)
    return _SPLIT_CACHE[key]


def emit_long(roots: dict, paradigm: str, splits, w, clfs):
    for sp in splits:
        for clf in clfs:
            m = load_split_cached(roots[clf], paradigm, sp)
            if m is None:
                continue
            res = m['results'].get(clf, {})
            for proto, cell in res.items():
                # denoiser a protocol is aware of (if DA)
                da_den = proto[len('denoiser_aware_'):] if proto.startswith(
                    'denoiser_aware_') else None
                for cond, met in cell.items():
                    kind, noise, snr, den = cond_parse(cond)
                    w.writerow([paradigm, sp, clf, proto, da_den or '',
                                kind, noise or '', '' if snr is None else snr,
                                den or '', met['acc'], met['macro-f1']])


def col_stats(rows, key):
    vals = [r[key] for r in rows]
    return (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1
            else 0.0, len(vals))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['seed', 'seediv'], default='seed')
    p.add_argument('--classifiers', nargs='+', choices=list(ALL_CLFS),
                   default=list(ALL_CLFS),
                   help="which arms to tabulate.  The published DE-arm CSVs "
                        "under paper_baselines/emotion_artifact{,_seediv}/ are "
                        "byte-reproducible with '--classifiers DGCNN GCBNet "
                        "--out <that dir>'.")
    p.add_argument('--out', default=None,
                   help="output directory override.  Defaults to the "
                        "wave-inclusive dir paper_baselines/"
                        "emotion_artifact_wave[_seediv], NOT the published "
                        "paper_baselines/emotion_artifact{,_seediv} -- adding "
                        "the raw-waveform classifiers to CLFS would otherwise "
                        "rewrite those published tables in place.")
    a = p.parse_args()
    ART = CFG[a.dataset]['art']
    ART_W = CFG[a.dataset]['wave_art']
    clfs = tuple(a.classifiers)
    # Each classifier is read from its own arm's root; the split *names* are
    # shared, so the schedule is their union -- if only one arm has run, the
    # other contributes no rows rather than silently borrowing its neighbour's.
    roots = {c: (ART_W if c in WAVE_CLFS else ART) for c in clfs}
    OUT = Path(a.out) if a.out else CFG[a.dataset]['wave_out']
    anchor_tag = CFG[a.dataset]['anchor_tag']
    OUT.mkdir(parents=True, exist_ok=True)
    for paradigm, n_split_expected in (('dep', 45), ('indep', 3)):
        splits = sorted(set(split_list(ART, paradigm))
                        | set(split_list(ART_W, paradigm)))
        header = ['paradigm', 'split', 'classifier', 'protocol', 'da_denoiser',
                  'kind', 'noise', 'snr', 'denoiser', 'acc', 'macro_f1']
        with (OUT / f'long_{paradigm}.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(header)
            emit_long(roots, paradigm, splits, w, clfs)
        ncomplete = sum(1 for sp in splits
                        if any(load_split_cached(roots[c], paradigm, sp)
                               is not None for c in clfs))

        # ---- aggregated headline table ----
        # columns = clean, noisy_{n}_{s}, den_{d}_{n}_{s}  x protocol
        with (OUT / f'agg_{paradigm}.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['classifier', 'protocol', 'condition', 'n_splits',
                        'acc_mean', 'acc_std', 'macro_f1_mean', 'macro_f1_std'])
            for clf in clfs:
                for proto in PROTOCOLS:
                    cells = {c: [] for c in
                             ['clean'] +
                             [f'noisy_{n}_{SNR_TAG[s]}' for n in NOISES for s in SNRS] +
                             [f'den_{d}_{n}_{SNR_TAG[s]}'
                              for d in DENOISERS for n in NOISES for s in SNRS]}
                    for sp in splits:
                        m = load_split_cached(roots[clf], paradigm, sp)
                        if m is None:
                            continue
                        cell = m['results'].get(clf, {}).get(proto, {})
                        for c in cells:
                            if c in cell:
                                cells[c].append(cell[c])
                    for c, ms in cells.items():
                        if not ms:
                            continue
                        am = statistics.mean(x['acc'] for x in ms)
                        ad = statistics.stdev(x['acc'] for x in ms) if len(ms) > 1 else 0.0
                        fm = statistics.mean(x['macro-f1'] for x in ms)
                        fd = statistics.stdev(x['macro-f1'] for x in ms) if len(ms) > 1 else 0.0
                        w.writerow([clf, proto, c, len(ms),
                                    f'{am:.6f}', f'{ad:.6f}', f'{fm:.6f}', f'{fd:.6f}'])
                # denoiser_aware per denoiser: clean + own-den conditions
                for den in DENOISERS:
                    proto = f'denoiser_aware_{den}'
                    cells = {c: [] for c in
                             ['clean'] +
                             [f'den_{den}_{n}_{SNR_TAG[s]}' for n in NOISES for s in SNRS]}
                    for sp in splits:
                        m = load_split_cached(roots[clf], paradigm, sp)
                        if m is None:
                            continue
                        cell = m['results'].get(clf, {}).get(proto, {})
                        for c in cells:
                            if c in cell:
                                cells[c].append(cell[c])
                    for c, ms in cells.items():
                        if not ms:
                            continue
                        w.writerow([clf, proto, c, len(ms),
                                    f'{statistics.mean(x["acc"] for x in ms):.6f}',
                                    f'{statistics.stdev(x["acc"] for x in ms) if len(ms) > 1 else 0.0:.6f}',
                                    f'{statistics.mean(x["macro-f1"] for x in ms):.6f}',
                                    f'{statistics.stdev(x["macro-f1"] for x in ms) if len(ms) > 1 else 0.0:.6f}'])
        print(f'[{a.dataset}/{paradigm}] {ncomplete}/{n_split_expected} '
              f'splits complete -> OUT long_{paradigm}.csv agg_{paradigm}.csv',
              flush=True)

    # ---- independent dep-anchor cross-check (frozen@clean == anchor part) ----
    with (OUT / 'clean_anchor_check.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'paradigm', 'split', 'classifier',
                    'artifact_acc', 'anchor_acc', 'match'])
        nunpaired = {}
        for clf in clfs:
            asum = ANCHOR / anchor_tag(clf) / 'summary.json'
            if not asum.exists():
                print(f'[{a.dataset}] no anchor summary {asum} -- skip check',
                      flush=True)
                continue
            anchor = json.loads(asum.read_text())
            bypart = {pid: r for pid, r in zip(anchor['part_ids'],
                                               anchor['per_round'])}
            for sp in split_list(ART, 'dep'):
                part = int(sp.split('_')[1])
                m = load_split_cached(roots[clf], 'dep', sp)
                if part not in bypart:
                    continue
                # An anchor can exist long before the grid does: the raw-waveform
                # arm's anchors come from Stage 2, while its cells only appear
                # once the frozen_clean grid has run in ITS OWN root.  Both
                # "this arm has no such split at all" and "it has the split but
                # not this classifier's cell" mean the same thing here --
                # nothing to compare -- and indexing straight into
                # m['results'][clf] would turn that ordinary ordering into a
                # KeyError that kills the whole aggregation, including the
                # long_*/agg_* tables already written above.  Every other loop in
                # this file already uses .get(); this one did not.
                cell = (m or {}).get('results', {}).get(clf, {}) \
                    .get('frozen_clean', {}).get('clean')
                if cell is None:
                    nunpaired[clf] = nunpaired.get(clf, 0) + 1
                    continue
                art = cell['acc']
                anch = bypart[part]['acc']
                w.writerow([a.dataset, 'dep', part, clf, art, anch,
                            'EXACT' if art == anch else f'diff={art - anch:.3e}'])
        # Say what was NOT compared.  An empty check file on its own reads as
        # "everything agreed" when it can equally mean "nothing was checked".
        for clf in clfs:
            n = nunpaired.get(clf, 0)
            if not n:
                continue
            root = roots[clf]
            why = ('no dep splits in its result root yet'
                   if not split_list(root, 'dep')
                   else 'grid cells not written yet')
            print(f'[{a.dataset}]   {clf}: {n}/45 dep splits unpaired '
                  f'({why}: {root}/dep) -- not compared', flush=True)
    print(f'[{a.dataset}] -> clean_anchor_check.csv', flush=True)


if __name__ == '__main__':
    main()
