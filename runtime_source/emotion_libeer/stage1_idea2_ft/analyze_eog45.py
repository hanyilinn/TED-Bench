#!/usr/bin/env python3
"""EOG-45 downstream aggregate + paired Holm test (SEED dep, idea-2 / Stage 1).

Reads results/downstream_pilot_EOG45_{DGCNN,GCBNet}.csv produced by
eval_downstream_pilot.py --out-tag _EOG45 (rows: part, clf, condition,
acc, macro_f1; condition in clean / noisy_EOG_+0dB / den_{den}_EOG_+0dB /
ft_{den}_EOG_+0dB) and, for each (classifier, denoiser), reports over the 45
dep parts the paired macro-F1 deltas vs the raw-noisy reference:

    d_base[p] = base_den[p] - noisy[p]     (off-the-shelf denoiser; the grid's
                                            negative arm on this domain)
    d_ft[p]   = ft_den[p]   - noisy[p]     (idea-2 fine-tuned denoiser)

The MI-grade decision criterion is denoised >= raw-noisy on dep (Holm over the
regime cells).  Test: one-sided paired Wilcoxon signed-rank on d_ft (and on
d_base) over n=45 parts, Holm-corrected across the 4 (classifier x denoiser)
regime cells.  Also prints ft-vs-base paired improvement (d_ft - d_base).

Clean mean is printed per classifier (the frozen_clean@clean reference on this
exact canonical split == the recompute-clean anchor split).

Usage:
  python3 emotion_libeer/stage1_idea2_ft/analyze_eog45.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
NPARTS = 45
CLFS = ['DGCNN', 'GCBNet']
DENS = ['EEGDnet', 'CT_DCENet']


def load(clf: str) -> dict:
    p = HERE / 'results' / f'downstream_pilot_EOG45_{clf}.csv'
    if not p.exists():
        raise SystemExit(f'missing {p}')
    d = {}
    for r in csv.DictReader(p.open()):
        d[(int(r['part']), r['condition'])] = float(r['macro_f1'])
    return d


def _paired(d, cond, parts) -> list:
    return [d[(p, cond)] for p in parts]


def holm(ps: list) -> list:
    """Holm-Bonferroni adjusted p-values (in the input order)."""
    order = np.argsort(ps)
    m = len(ps)
    adj = [0.0] * m
    for rank, i in enumerate(order):
        adj[i] = min(1.0, ps[i] * (m - rank))
    # enforce monotonicity from the smallest
    out = list(adj)
    prev = 1.0
    for i in order:                      # ascending p
        out[i] = min(prev, adj[i])
        prev = out[i]
    return out


def main():
    parts = list(range(1, NPARTS + 1))
    rows = []
    for clf in CLFS:
        d = load(clf)
        clean = np.mean(_paired(d, 'clean', parts))
        print(f'=== {clf} (n={NPARTS} dep parts, canonical split) ===')
        print(f'clean mean macro-F1 = {clean:.4f}  (frozen_clean@clean ref)')
        print(f'{"den":10s} {"noisy":>7s} {"base":>7s} {"ft":>7s} '
              f'{"d_base":>7s} {"d_ft":>7s} {"n>0 d_ft":>9s}')
        clf_ps = []
        for den in DENS:
            noisy = np.array(_paired(d, 'noisy_EOG_+0dB', parts))
            base = np.array(_paired(d, f'den_{den}_EOG_+0dB', parts))
            ft = np.array(_paired(d, f'ft_{den}_EOG_+0dB', parts))
            db = base - noisy
            df = ft - noisy
            # one-sided: denoised >= raw-noisy  (drop zero-diff pairs)
            def ws(x):
                nnz = x[x != 0]
                if len(nnz) < 5:
                    return 1.0
                stat, pv = wilcoxon(nnz, alternative='greater')
                return float(pv)
            p_ft = ws(df)
            p_base = ws(db)
            clf_ps += [p_ft, p_base]
            imp = df - db                      # ft vs base (paired, signed)
            def ws2(x):
                nnz = x[x != 0]
                return 1.0 if len(nnz) < 5 else float(
                    wilcoxon(nnz, alternative='greater')[1])
            p_imp = ws2(imp)
            rows.append({'clf': clf, 'den': den,
                         'clean': clean, 'noisy': noisy.mean(),
                         'base': base.mean(), 'ft': ft.mean(),
                         'd_base': db.mean(), 'd_ft': df.mean(),
                         'n_pos_dft': int((df > 0).sum()),
                         'p_ft_oneside': p_ft, 'p_base_oneside': p_base,
                         'p_ft_vs_base': p_imp})
            print(f'{den:10s} {noisy.mean():7.3f} {base.mean():7.3f} '
                  f'{ft.mean():7.3f} {db.mean():+7.3f} {df.mean():+7.3f} '
                  f'{(df > 0).sum():5d}/{NPARTS}')
        # Holm across the 4 cells of this clf (2 den x [d_ft, d_base])
        adj = holm([r['p_ft_oneside'] for r in rows if r['clf'] == clf] +
                   [r['p_base_oneside'] for r in rows if r['clf'] == clf])
        for i, r in enumerate([r for r in rows if r['clf'] == clf]):
            r['holm_ft'] = adj[i]
            r['holm_base'] = adj[i + 2]
            print(f"  {r['den']}: Holm(d_ft)={adj[i]:.4g} "
                  f"Holm(d_base)={adj[i+2]:.4g} "
                  f"p_ft_vs_base={r['p_ft_vs_base']:.4g}")
        print()

    import csv as _csv
    out = HERE / 'results' / 'eog45_holm.csv'
    with out.open('w', newline='') as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'[eog45] DONE -> {out}')


if __name__ == '__main__':
    main()
