#!/usr/bin/env python3
"""Supplementary per-cell paired significance (appendix source), 5 denoisers.

The main claims live in paper_main_table_mi_v2.py at REGIME level (per split,
mean over classifiers).  This script keeps the old per-CELL exhaustiveness the
design doc assigns to the appendix: every (dataset x regime x classifier) cell
is tested separately, every denoiser pair within each protocol is compared, and
the SNR decomposition is reported uncorrected.  Vocabulary and loader come from
paper_figures/fig_common.py (single 5-denoiser source of truth).

Unit = split, strictly paired; Wilcoxon two-sided (exact n<6); Holm WITHIN each
row block written to a file, labelled per row by its (cell, comparison) key so
the appendix can be filtered without ambiguity.  OpenBMI zero_cal n=5 has a
two-sided floor p=0.0625 — flagged 'desc' in the header comment only; values
are still reported.

Outputs: paper_stats/sig_{recovery,protocol,denoiser,testtime,augraw}.csv
"""
import csv, os, sys
from itertools import combinations
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "paper_figures"))
import fig_common as fc

OUT = os.path.join(HERE, "paper_stats")
os.makedirs(OUT, exist_ok=True)

CLFS = ("EEGNetRef", "IFNet")
DN = {"EEGNetRef": "EEGNet", "IFNet": "IFNet"}
DEN = fc.DENOISERS
KEYS = ("-5.0dB", "0.0dB", "5.0dB", "all")
RAW = "frozen_raw"
CLS_FAM = ["R_DA", "R_frozen"]  # only used to mark protocol in recovery names


def cellname(cell):
    return (cell[0], cell[1], DN[cell[2]])


def vec(cell, pipe, key):
    """per-split vector (%) of a pipeline at SNR key (or all) for one classifier cell."""
    return fc.cell_vec(cell, pipe, key)


def write(name, rows):
    """rows: list of (header_key_tuple, comparison_name, d_vec).  Holm is applied
    per (task, paradigm, classifier) block so heterogeneous cells never share a
    correction family; raw p is reported alongside so the appendix can be
    filtered by the reader without trusting an over-aggressive big-grid q."""
    path = os.path.join(OUT, f"sig_{name}.csv")
    blocks = {}
    for key3, cname, d in rows:
        blocks.setdefault(key3, []).append((key3, cname, d))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "paradigm", "classifier", "comparison", "n", "delta_pp",
                    "ci95_lo", "ci95_hi", "wilcoxon_p", "pairedt_p", "holm_p", "sign",
                    "n_pos", "n_neg"])
        for blk in blocks.values():
            stats = [fc.paired_stats(d) for (_, _, d) in blk]
            qs = fc.holm([s["p_w"] for s in stats])
            for (key3, cname, _), st_, q in zip(blk, stats, qs):
                w.writerow([*key3, cname, st_["n"], f"{st_['d']:.3f}", f"{st_['lo']:.3f}",
                            f"{st_['hi']:.3f}", f"{st_['p_w']:.4f}", f"{st_['p_t']:.4f}", f"{q:.4f}",
                            st_["sign"], st_["npos"], st_["nneg"]])
    print(f"wrote {path} ({len(rows)} tests, {len(blocks)} per-cell Holm blocks)")


# ---- sig_recovery: each remedy (DA/frozen per denoiser) vs raw baseline, per SNR
rows = []
for cell in fc.CELLS:
    for proto in ("DA", "frozen"):
        for den in DEN:
            pipe = f"{proto}_{den}"
            for key in KEYS:
                rows.append((cellname(cell), f"{proto}({den}) vs raw_noisy @ {key}",
                             vec(cell, pipe, key) - vec(cell, RAW, key)))
write("recovery", rows)

# ---- sig_testtime: frozen+den vs frozen raw, per SNR (redundant with the
#      recovery rows for the frozen protocol; kept for the old file's contract)
rows = []
for cell in fc.CELLS:
    for den in DEN:
        for key in KEYS:
            rows.append((cellname(cell), f"frozen+{den} vs frozen_raw @ {key}",
                         vec(cell, f"frozen_{den}", key) - vec(cell, RAW, key)))
write("testtime", rows)

# ---- sig_protocol: mean-over-5-denoiser gain (vs frozen_raw) protocol ranking
rows = []
for cell in fc.CELLS:
    gains = {}
    for proto in ("frozen", "aug", "DA"):
        gains[proto] = np.mean([vec(cell, f"{proto}_{d}", "all") for d in DEN], axis=0) \
                       - vec(cell, RAW, "all")
    rows.append((cellname(cell), "DA(5-den mean) > frozen(5-den mean) gain",
                 gains["DA"] - gains["frozen"]))
    rows.append((cellname(cell), "DA(5-den mean) > aug(5-den mean) gain",
                 gains["DA"] - gains["aug"]))
    rows.append((cellname(cell), "aug(5-den mean) > frozen(5-den mean) gain",
                 gains["aug"] - gains["frozen"]))
write("protocol", rows)

# ---- sig_denoiser: every pair of denoisers within the same protocol (all & -5dB)
rows = []
for cell in fc.CELLS:
    for proto in ("frozen", "aug", "DA"):
        for a, b in combinations(DEN, 2):       # a < b by canonical order; delta = b - a
            for key in ("all", "-5.0dB"):
                rows.append((cellname(cell), f"{b} vs {a} [{proto}] @ {key}",
                             vec(cell, f"{proto}_{b}", key) - vec(cell, f"{proto}_{a}", key)))
write("denoiser", rows)

# ---- sig_augraw: noise-augmentation-only (no denoiser) vs frozen raw, per SNR
rows = []
for cell in fc.CELLS:
    for key in KEYS:
        rows.append((cellname(cell), f"aug_raw vs frozen_raw @ {key}",
                     vec(cell, "aug_raw", key) - vec(cell, RAW, key)))
write("augraw", rows)

print("done. outputs in", OUT)
