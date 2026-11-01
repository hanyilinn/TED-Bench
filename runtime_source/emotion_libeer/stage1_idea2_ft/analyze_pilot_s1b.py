#!/usr/bin/env python3
"""Aggregate the Stage-1 (idea-2) S1b downstream pilot over sampled parts.

Reads results/downstream_pilot_{DGCNN,GCBNet}.csv (rows: part, clf, condition,
acc, macro_f1) produced by eval_downstream_pilot.py for the 6 sampled dep parts
at 0 dB, and prints, per (clf, noise, den):

  mean over parts of  macro-F1
    raw_noisy, base_den, ft_den
  and the paired deltas
    d_base = base_den - raw_noisy     (the grid's negative arm on this subset)
    d_ft   = ft_den   - raw_noisy     (idea 2)

The decision rule from the analysis plan is denoised >= raw-noisy on dep (the
pilot reads d_ft direction across the sampled parts).
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARTS = [1, 10, 19, 27, 36, 45]
NOISES = ['EOG', 'EMG']
DENS = ['EEGDnet', 'CT_DCENet']
CLFS = ['DGCNN', 'GCBNet']


def load(clf):
    rows = list(csv.DictReader((HERE / 'results'
                                / f'downstream_pilot_{clf}.csv').open()))
    d = {}
    for r in rows:
        key = (int(r['part']), r['condition'])
        d[key] = float(r['macro_f1'])
    return d


def main():
    for clf in CLFS:
        d = load(clf)
        print(f'=== {clf} (mean macro-F1 over parts {PARTS}; n parts per cell) ===')
        print(f'{"noise":5s} {"den":10s} {"noisy":>7s} {"base":>7s} {"ft":>7s} '
              f'{"d_base":>7s} {"d_ft":>7s}')
        for noise in NOISES:
            for den in DENS:
                vals = defaultdict(list)
                for part in PARTS:
                    noisy = d.get((part, f'noisy_{noise}_+0dB'))
                    base = d.get((part, f'den_{den}_{noise}_+0dB'))
                    ft = d.get((part, f'ft_{den}_{noise}_+0dB'))
                    if noisy is None or base is None or ft is None:
                        continue
                    vals['noisy'].append(noisy)
                    vals['base'].append(base)
                    vals['ft'].append(ft)
                if not vals['noisy']:
                    continue
                n = len(vals['noisy'])
                mn = np.mean(vals['noisy'])
                mb = np.mean(vals['base'])
                mf = np.mean(vals['ft'])
                db = mb - mn
                df = mf - mn
                print(f'{noise:5s} {den:10s} {mn:7.3f} {mb:7.3f} {mf:7.3f} '
                      f'{db:+7.3f} {df:+7.3f}   (n={n})')
        print()


if __name__ == '__main__':
    main()
