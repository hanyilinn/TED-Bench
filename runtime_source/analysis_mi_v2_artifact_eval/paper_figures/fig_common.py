#!/usr/bin/env python3
"""Shared loader + IEEE double-column plotting style for the benchmark paper figures.

All figures read only the aggregated CSV products produced by the verified analysis:
    balanced_accuracy_long.csv      -> per-split, per-condition balanced accuracy
    paper_stats/primary_*.csv       -> verified paired significance (main claims)
    denoising_quality.csv           -> per-condition signal-domain metrics
Ground truth units: balanced accuracy in [0,1] internally; everything plotted/annotated in %.

This is the SINGLE source of the denoiser vocabulary for the whole paper layer:
DENOISERS lists the five benchmark denoisers in canonical order and every pipeline
token is derived from it.  Paper scripts one directory up import this module via
sys.path so the two vocabularies can never drift apart again.
"""
import csv, os
from itertools import product
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # analysis_mi_v2_artifact_eval/
LONG = os.path.join(ROOT, "balanced_accuracy_long.csv")
QUAL = os.path.join(ROOT, "denoising_quality.csv")
PRIM = os.path.join(ROOT, "paper_stats", "primary_{}.csv")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

# --------------------------------------------------------------------------
# Denoiser vocabulary  (single source of truth for the 5-model benchmark)
# --------------------------------------------------------------------------
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN", "ResCNN", "CT_DCENet")
# Compact axis/tick labels and full display names.
DEN_SHORT = {"EEGDnet": "EEGD", "EEGIFNet": "EEGIF", "SimpleCNN": "S-CNN",
             "ResCNN": "R-CNN", "CT_DCENet": "CT-DCN"}
DEN_FULL = {"EEGDnet": "EEGDnet", "EEGIFNet": "EEGIFNet", "SimpleCNN": "SimpleCNN",
            "ResCNN": "ResCNN", "CT_DCENet": "CT-DCENet"}

PROTO_FULL = {"frozen_clean": "frozen", "noise_augmented": "aug", "denoiser_aware": "DA"}
# Historical figure baseline, retained to reproduce existing numbers.
# DA here is SYSTEM GAIN vs frozen raw-noisy, not a same-decoder plug-in gain.
# The legacy table has no DA raw-noisy anchor. New replay controls and explicit
# estimands live in benchmark_v1; never relabel this baseline as matched P3.
RECOV_BASELINE = {"frozen": "frozen_raw", "aug": "aug_raw", "DA": "frozen_raw"}
EFFECT_LABEL = {"frozen": "Plug-in gain", "aug": "Plug-in gain", "DA": "System gain vs frozen noisy"}

def pipe_id(train_proto, den):
    """(train_protocol, test_denoiser-or-None) -> pipeline token, e.g. 'DA_EEGDnet' / 'frozen_raw'."""
    return f"{PROTO_FULL[train_proto]}_{den if den else 'raw'}"

PIPE = {("frozen_clean", "none"): "frozen_raw", ("noise_augmented", "none"): "aug_raw"}
for _d in DENOISERS:
    for _p in ("frozen_clean", "noise_augmented", "denoiser_aware"):
        PIPE[(_p, _d)] = pipe_id(_p, _d)

def pipe_proto(pipe):
    """'frozen' | 'aug' | 'DA'"""
    return pipe.split("_", 1)[0]

def pipe_den(pipe):
    """denoiser name, or 'raw' for the two raw pipes."""
    return pipe.split("_", 1)[1]

def is_den_pipe(pipe):
    return pipe != "frozen_raw" and pipe != "aug_raw"

def pipe_label(pipe, compact=False):
    """Human label for a pipeline token, e.g. 'DA(EEGDnet)', 'frozen + ResCNN'."""
    pre, den = pipe.split("_", 1)
    dsp = DEN_SHORT if compact else DEN_FULL
    if den == "raw":
        return {"frozen": "frozen\nraw", "aug": "aug\nraw"}[pre] if compact else f"{pre} raw"
    if pre == "DA":
        return f"DA({dsp[den]})"
    return f"{pre} +{dsp[den]}"

# Clean-input eval exists only for the two raw pipes and for every DA_<den>
# pipe (the denoiser-aware classifier on clean test).  Denoisers are applied
# only to noisy input, so no frozen_<den>/aug_<den> clean cell exists.
def clean_pipes():
    return ("frozen_raw", "aug_raw") + tuple(f"DA_{d}" for d in DENOISERS)

CLF_SHORT = {"EEGNetRef": "EEGNet", "IFNet": "IFNet", "EEGNet": "EEGNet"}

def clf_label(x):
    return CLF_SHORT.get(x, x)
TASK_SHORT = {"mi_bci": "BCIC-IV-2a", "openbmi_mi": "OpenBMI-SM20"}
PAR_SHORT = {"cross_session": "cross-session", "zero_cal": "zero-calibration"}
TASK_S = {"mi_bci": "BCIC", "openbmi_mi": "OpenBMI"}
PAR_S = {"cross_session": "CS", "zero_cal": "zero-cal"}
CHANCE = {"mi_bci": 25.0, "openbmi_mi": 50.0}
NOISES = ("ECG", "EMG", "EOG", "motion")
SNRS = ("-5.0dB", "0.0dB", "5.0dB")
NOISE_LABEL = {"ECG": "ECG", "EMG": "EMG", "EOG": "EOG", "motion": "Motion"}

# ---------- IEEE double-column style -----------------------------------------
COL_W = 3.5      # inches, single column
TEXT_W = 7.2     # inches, double column (two figures side by side)
def ieee_style():
    plt.rcParams.update({
        "figure.dpi": 200, "savefig.dpi": 300,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 6.8, "axes.linewidth": 0.6,
        "lines.linewidth": 1.0, "lines.markersize": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
    })

# Model hues (colourblind-safe Okabe-Ito subset) and neutral concept colours.
# Concept tokens (raw/clean/frozen/aug input & protocol states) are kept in a
# distinct gray/black scale so they can never clash with a model hue on shared
# axes.  D / IF aliases are retained for any inline legend code.
DEN_COLOR = {"EEGDnet": "#0072B2", "EEGIFNet": "#D55E00", "SimpleCNN": "#CC79A7",
             "ResCNN": "#009E73", "CT_DCENet": "#E69F00"}
C = dict(D="#0072B2", IF="#D55E00", raw="#8C8C8C", clean="#000000",
         aug="#A6A6A6", frozen="#5A5A5A", black="#000000")

def save(fig, name, w=COL_W, h=None):
    if h is None:
        h = fig.get_figheight()
    fig.set_size_inches(w, h)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight")
    print("wrote", name)

# ---------- data loading ------------------------------------------------------
rows = {}
_splits = {}
with open(LONG) as f:
    for r in csv.DictReader(f):
        v = r["balanced_accuracy"].strip()
        if not v:
            continue
        key = (r["task"], r["paradigm"], r["split"], r["classifier"],
               PIPE[(r["train_protocol"], r["test_denoiser"])],
               r["noise_type"] or None, r["snr_db"] or None)
        rows[key] = float(v)
        c = (r["task"], r["paradigm"], r["classifier"])
        _splits.setdefault(c, [])
        if r["split"] not in _splits[c]:
            _splits[c].append(r["split"])

CELLS = sorted(_splits)          # (task, paradigm, classifier)
REGIMES = sorted({(t, p) for (t, p, _) in CELLS})
_regime_splits = {}
for (t, p, _c) in CELLS:
    _regime_splits.setdefault((t, p), _splits[(t, p, "EEGNetRef")])

def splits_of(cell):
    return list(_splits[cell])

def regime_splits(t, p):
    return list(_regime_splits[(t, p)])

def get(cell, split, pipe, noise=None, snr=None):
    t, p, clf = cell
    return rows[(t, p, split, clf, pipe, noise, snr)]

def split_val(cell, split, pipe, key):
    """per-split accuracy (%) at 'all' (4 noise x 3 snr) or a single SNR; 'clean'."""
    if key == "clean":
        return get(cell, split, pipe, None, None) * 100.0 if pipe in clean_pipes() else np.nan
    if key == "all":
        return float(np.mean([get(cell, split, pipe, n, g) for n in NOISES for g in SNRS])) * 100.0
    return float(np.mean([get(cell, split, pipe, n, key) for n in NOISES])) * 100.0

def cell_vec(cell, pipe, key="all"):
    """across-split vector (%), already in the per-split all-noisy metric."""
    return np.array([split_val(cell, s, pipe, key) for s in splits_of(cell)], float)

def cell_stats(cell, pipe, key="all"):
    v = cell_vec(cell, pipe, key)
    v = v[~np.isnan(v)]
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), len(v)

def per_split_pipe_regime(t, p, pipe, clfs=("EEGNetRef", "IFNet"), key="all"):
    """per-split, mean over classifiers, of all-noisy accuracy for `pipe`."""
    out = {}
    for s in regime_splits(t, p):
        vals = [split_val((t, p, c), s, pipe, key) for c in clfs]
        out[s] = float(np.mean([v for v in vals if not np.isnan(v)]))
    return out

def deltas_regime(t, p, pipeA, pipeB, clfs=("EEGNetRef", "IFNet"), key="all"):
    """per-split (B - A), mean over classifiers; % points."""
    return np.array([per_split_pipe_regime(t, p, pipeB, clfs, key)[s]
                     - per_split_pipe_regime(t, p, pipeA, clfs, key)[s]
                     for s in regime_splits(t, p)])

def deltas_cell(cell, pipeA, pipeB, key="all"):
    return cell_vec(cell, pipeB, key) - cell_vec(cell, pipeA, key)

# Recovery (pp, per split, mean over classifiers) of a denoiser under a train
# protocol, relative to that protocol's raw baseline (see RECOV_BASELINE).
def recovery_deltas(t, p, proto, den, clfs=("EEGNetRef", "IFNet"), key="all"):
    raw_pipe = RECOV_BASELINE[proto]
    return deltas_regime(t, p, raw_pipe, f"{proto}_{den}", clfs, key)

# ---------- signal-domain loading ---------------------------------------------
QUAL_ROWS = []
if os.path.exists(QUAL):
    with open(QUAL) as f:
        QUAL_ROWS = list(csv.DictReader(f))

def _sig_by_cond(metric):
    by = {}
    for r in QUAL_ROWS:
        by.setdefault((r["task"], r["paradigm"], r["noise_type"], r["snr_db"]), {})[r["denoiser"]] = float(r[metric])
    return by

# metric: one of CC_mean / RRMSE_mean / SNR_improvement_mean; best: higher=1, lower=0.
def signal_ranking(metric, best_higher=True):
    """Per (regime, noise, snr) condition, rank the present denoisers by `metric`.
    Returns {denoiser: list of (condition, metric_value, rank)} plus per-denoiser
    win counts against each competitor (number of conditions where this denoiser
    beats that competitor).  Condition-level only (no split-level pairing)."""
    by = _sig_by_cond(metric)
    wins = {a: {b: 0 for b in DENOISERS if b != a} for a in DENOISERS}
    ranks = {d: [] for d in DENOISERS}
    for cond, vals in by.items():
        if not set(DENOISERS) <= set(vals):
            continue
        ordered = sorted(DENOISERS, key=lambda d: vals[d], reverse=best_higher)
        for i, d in enumerate(ordered):
            ranks[d].append((cond, vals[d], i + 1))
        for a in DENOISERS:
            for b in DENOISERS:
                if a != b and (vals[a] > vals[b] if best_higher else vals[a] < vals[b]):
                    wins[a][b] += 1
    return by, ranks, wins

# ---------- paired statistics ------------------------------------------------
def fmt_p(p):
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"

def stars(p_raw, p_holm=None):
    if p_holm is not None and p_holm < 0.05:
        return "**"
    if p_raw < 0.05:
        return "*"
    return ""

def holm(ps):
    """Holm-Bonferroni step-down over raw p-values; cap at 1.0.
    q_(j) = max_{i<=j} (m-i+1) p_(i)  (non-decreasing in sorted order)."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out = [1.0] * len(ps)
    k = len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min((k - rank) * ps[i], 1.0))
        out[i] = running
    return out

def err_ci(x, seed=20260902, nboot=10000):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    # vectorized resampling: (nboot, n) draws, mean over columns
    b = rng.choice(x, size=(nboot, len(x)), replace=True).mean(axis=1)
    return np.percentile(b, [2.5, 97.5])

def wilcox_p(d):
    import scipy.stats as st
    dd = d[np.abs(d) > 1e-12]
    m = len(dd)
    if m == 0:
        return 1.0
    if m < 6:
        T = np.abs(dd).sum()
        tot = sum(1 for sg in product([-1, 1], repeat=m) if (np.array(sg) * dd).sum() >= T)
        return min(1.0, 2 * tot / 2**m)
    return float(st.wilcoxon(dd)[1])

def paired_stats(d):
    """Full two-sided stat set on a per-split delta vector `d` (units: pp).
    d = b - a (paired) or a one-sample recovery vector vs 0; both reduce to a
    signed test of d against 0, so ttest_1samp(d) is exact in every case.
    Returns dict(n, d=mean pp, lo/hi=bootstrap 95% CI pp, p_w, p_t, npos, nneg, sign)."""
    import scipy.stats as st
    d = np.asarray(d, float)
    lo, hi = err_ci(d)
    return dict(n=len(d), d=float(d.mean()), lo=float(lo), hi=float(hi),
                p_w=wilcox_p(d), p_t=float(st.ttest_1samp(d, 0.0)[1]),
                npos=int((d > 1e-12).sum()), nneg=int((d < -1e-12).sum()),
                sign="pos" if (d > 1e-12).sum() > (d < -1e-12).sum()
                else ("neg" if (d < -1e-12).sum() > (d > 1e-12).sum() else "tie"))

# ---------- peer ranking (best-vs-rest, subject-level paired) -----------------
def rank_recovery(t, p, proto, clfs=("EEGNetRef", "IFNet")):
    """Rank the denoisers in regime (t,p) under train protocol `proto` by their
    mean recovery (pp at all_noisy, mean over classifiers).
    Returns (ordered list of denoisers best-first, {den: recovery vector})."""
    recs = {d: recovery_deltas(t, p, proto, d, clfs) for d in DENOISERS}
    order = sorted(DENOISERS, key=lambda d: recs[d].mean(), reverse=True)
    return order, recs
