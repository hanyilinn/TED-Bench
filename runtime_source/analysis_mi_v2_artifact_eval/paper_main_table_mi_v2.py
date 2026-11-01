#!/usr/bin/env python3
"""Paper main results (17-pipeline full table) + regime-level primary significance.

Vocabulary, loader, split bookkeeping and every statistic come from
paper_figures/fig_common.py (the single 5-denoiser source of truth).

Main table  main_table_allnoisy.csv : 8 (dataset x regime x classifier) cells
            x 17 pipelines: {frozen_raw, aug_raw} + {frozen, aug, DA} x 5
            denoisers, each with all/sd/m5/p5 columns; clean reference included.

Primary claims are pre-registered REGIME-level families (per split, mean over
the two classifier backbones; n = 9 / 9 / 54 / 5 splits):
  R_DA     DA recovery of the 5-denoiser mean > 0            BCIC CS / zero, OpenBMI CS (Holm x3)
  R_frozen frozen+test-time recovery of the 5-den mean > 0   same 3 (Holm x3)
  RANK_DA  within-regime DA recovery ranking: each of the 4  each regime a Holm family of 4
  RANK_frozen  same under frozen+den                          (same 3 regimes)
  P        DA 5-den-mean gain > frozen 5-den-mean gain       3 regimes (Holm x3)  [+ descriptive DA vs aug, aug vs frozen]
OpenBMI zero_cal (n=5, two-sided floor p=0.0625) is reported descriptively
everywhere and never enters a correction family.

Two-sided paired Wilcoxon (exact for n<6) is the main test, paired t reported
as robustness; effect size = per-split delta in percentage points with bootstrap
95% CI (10,000 draws, seed 20260902).  * p<0.05; ** Holm-corrected q<0.05.
"""
import csv, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "paper_figures"))
import fig_common as fc          # loads balanced_accuracy_long.csv once

OUT = os.path.join(HERE, "paper_stats")
os.makedirs(OUT, exist_ok=True)

CLFS = ("EEGNetRef", "IFNet")
DN = {"EEGNetRef": "EEGNet", "IFNet": "IFNet"}
REGIMES = [("mi_bci", "cross_session"), ("mi_bci", "zero_cal"),
           ("openbmi_mi", "zero_cal"), ("openbmi_mi", "cross_session")]
TESTABLE = [r for r in REGIMES if len(fc.regime_splits(*r)) >= 6]   # drop OpenBMI zero (n=5)
MAIN_PIPES = (["frozen_raw", "aug_raw"]
              + [f"frozen_{d}" for d in fc.DENOISERS]
              + [f"aug_{d}" for d in fc.DENOISERS]
              + [f"DA_{d}" for d in fc.DENOISERS])                  # 17


def cellname(cell):
    return (cell[0], cell[1], DN[cell[2]])


def cell_split_val(cell, s, pipe, key):
    return fc.split_val(cell, s, pipe, key)


# ---------------------------------------------------------------- main table
tbl_rows = []
for cell in fc.CELLS:
    rec = dict(task=cell[0], paradigm=cell[1], classifier=DN[cell[2]], n=len(fc.splits_of(cell)))
    rec["clean"] = np.mean([cell_split_val(cell, s, "frozen_raw", "clean") for s in fc.splits_of(cell)])
    for p in MAIN_PIPES:
        v = np.array([cell_split_val(cell, s, p, "all") for s in fc.splits_of(cell)])
        rec[f"{p}_all"] = v.mean()
        rec[f"{p}_all_sd"] = v.std(ddof=1)
        rec[f"{p}_m5"] = np.mean([cell_split_val(cell, s, p, "-5.0dB") for s in fc.splits_of(cell)])
        rec[f"{p}_p5"] = np.mean([cell_split_val(cell, s, p, "5.0dB") for s in fc.splits_of(cell)])
    tbl_rows.append(rec)

cols = ["task", "paradigm", "classifier", "n", "clean"]
for p in MAIN_PIPES:
    cols += [f"{p}_all", f"{p}_all_sd", f"{p}_m5", f"{p}_p5"]
with open(os.path.join(OUT, "main_table_allnoisy.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, cols); w.writeheader()
    for r in tbl_rows:
        w.writerow(r)
print(f"wrote main_table_allnoisy.csv ({len(tbl_rows)} rows x {len(cols)} cols)")

# ------------------------------------------------- regime-level primitives ---
def per_den_recovery(t, p, proto):
    """{den: per-split recovery vector (pp, mean over classifiers)} under proto."""
    return {d: fc.recovery_deltas(t, p, proto, d, CLFS) for d in fc.DENOISERS}

def den_mean_recovery(t, p, proto):
    """per-split recovery of the 5-denoiser mean (pp, mean over classifiers)."""
    return np.mean([fc.recovery_deltas(t, p, proto, d, CLFS) for d in fc.DENOISERS], axis=0)

def proto_gain(t, p, proto):
    """per-split lift of proto vs the common reference frozen_raw, mean over 5 denoisers."""
    return np.mean([fc.deltas_regime(t, p, "frozen_raw", f"{proto}_{d}", CLFS) for d in fc.DENOISERS], axis=0)


# ---------------------------------------------------------------- significance
HEADER = ["task", "paradigm", "classifier", "comparison", "n", "delta_pp",
          "ci_lo", "ci_hi", "wilcoxon_p", "pairedt_p", "holm_p", "sign", "n_pos", "n_minus"]

def run(name, rows):
    """rows: dicts with 'cell' (3 tuple), 'name', 'd' (pp vector). Holm applied by caller
    via supplied q values in each row dict."""
    with open(os.path.join(OUT, f"primary_{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for t in rows:
            st_ = fc.paired_stats(t["d"])
            w.writerow([*t["cell"], t["name"], st_["n"], f"{st_['d']:.3f}", f"{st_['lo']:.3f}",
                        f"{st_['hi']:.3f}", f"{st_['p_w']:.4f}", f"{st_['p_t']:.4f}", f"{t['q']:.4f}",
                        st_["sign"], st_["npos"], st_["nneg"]])
    print(f"wrote primary_{name}.csv ({len(rows)} tests)")


def holm_tag(row_list):
    ps = [fc.paired_stats(r["d"])["p_w"] for r in row_list]
    qs = fc.holm(ps)
    for r, q in zip(row_list, qs):
        r["q"] = q
    return row_list


# ---- R_DA / R_frozen : 5-den mean recovery > 0, per testable regime ----------
rows = []
for proto, claim in (("DA", "DA recovery (5-den mean) vs raw_noisy"),
                     ("frozen", "frozen+den recovery (5-den mean) vs raw_noisy")):
    for (t, p) in REGIMES:
        d = den_mean_recovery(t, p, proto)
        fam = "R_DA" if proto == "DA" else "R_frozen"
        rows.append(dict(cell=(t, p, fam), name=claim, d=d,
                         testable=(t, p) in TESTABLE))
# Holm within protocol family across the three testable regimes
for proto in ("DA", "frozen"):
    test_rows = [r for r in rows if r["cell"][2] == (f"R_{proto}") and r["testable"]]
    qs = fc.holm([fc.paired_stats(r["d"])["p_w"] for r in test_rows])
    for r, q in zip(test_rows, qs):
        r["q"] = q
    for r in rows:
        if r["cell"][2] == f"R_{proto}" and not r["testable"]:
            r["q"] = float("nan")   # descriptive cell, no family
run("recovery", rows)

# ---- RANK_DA / RANK_frozen : within-regime denoiser ranking vs best ----------
rows = []
for proto in ("DA", "frozen"):
    for (t, p) in TESTABLE:
        rec = per_den_recovery(t, p, proto)
        order = sorted(fc.DENOISERS, key=lambda d: rec[d].mean(), reverse=True)
        best = order[0]
        fam_rows = []
        for den in order[1:]:                       # the 4 challengers
            d = rec[best] - rec[den]                # positive: challenger below best
            fam_rows.append(dict(cell=(t, p, proto), name=f"{best} > {den}",
                                 d=d, best=best, den=den))
        rows += holm_tag(fam_rows)
run("rank", rows)

# ---- P : DA gain vs frozen gain (and descriptive protocol pairs) -------------
rows = []
for (t, p) in REGIMES:
    g_da = proto_gain(t, p, "DA")
    g_fr = proto_gain(t, p, "frozen")
    g_a = proto_gain(t, p, "aug")
    # main P rows (testable only) plus descriptive pair rows for completeness
    rows.append(dict(cell=(t, p, "P"), name="DA gain > frozen gain (5-den mean)",
                     d=g_da - g_fr, testable=(t, p) in TESTABLE))
    rows.append(dict(cell=(t, p, "desc"), name="DA gain > aug gain (5-den mean)", d=g_da - g_a, q=float("nan")))
    rows.append(dict(cell=(t, p, "desc"), name="aug gain > frozen gain (5-den mean)", d=g_a - g_fr, q=float("nan")))
p_rows = [r for r in rows if r["cell"][2] == "P" and r["testable"]]
qs = fc.holm([fc.paired_stats(r["d"])["p_w"] for r in p_rows])
for r, q in zip(p_rows, qs):
    r["q"] = q
for r in rows:
    if r["cell"][2] == "P" and not r["testable"]:
        r["q"] = float("nan")
run("protocol", rows)

# ---- AUGRAW : does noise augmentation alone lift the frozen baseline? --------
rows = []
for (t, p) in REGIMES:
    d = fc.deltas_regime(t, p, "frozen_raw", "aug_raw", CLFS)     # aug_raw - frozen_raw
    rows.append(dict(cell=(t, p, "desc"), name="aug_raw vs frozen_raw",
                     d=d, q=float("nan"), testable=(t, p) in TESTABLE))
run("augraw", rows)

# ---- summary printout for cross-checks --------------------------------------
print("\n=== regime-level recovery of the 5-denoiser mean (pp, all-noisy) ===")
for proto in ("DA", "frozen"):
    for (t, p) in REGIMES:
        d = den_mean_recovery(t, p, proto)
        s = fc.paired_stats(d)
        print(f"  {proto:6s} {t:11s} {p:12s} n={s['n']:2d} mean={s['d']:+6.2f}  "
              f"CI=[{s['lo']:+.2f},{s['hi']:+.2f}] p_w={s['p_w']:.4f} p_t={s['p_t']:.4f}")
print("done")
