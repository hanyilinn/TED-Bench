#!/usr/bin/env python3
"""Fig. 2  Paired per-split balanced accuracy across clean / raw-noisy / DA.

8 panels (dataset-regime x classifier). Each thin line is one split (paired
trajectory clean -> raw -> DA); DA is the 5-denoiser mean, and the individual
denoiser DA endpoints are scattered as coloured dots at the rightmost column
(so the reader sees both the mean lift and the spread of the five denoisers).
Chance level dashed.
"""
import numpy as np
import fig_common as fc
import matplotlib.pyplot as plt

fc.ieee_style()
ORDER = [("mi_bci", "cross_session"), ("mi_bci", "zero_cal"),
         ("openbmi_mi", "cross_session"), ("openbmi_mi", "zero_cal")]
CLFS = ["EEGNetRef", "IFNet"]
DEN = fc.DENOISERS
CONDS = [("clean", "frozen_raw", "clean"), ("raw noisy", "frozen_raw", "all"), ("DA (5-den mean)", "DA", "all")]
CC = {"clean": fc.C["clean"], "raw noisy": "#9A9A9A", "DA (5-den mean)": fc.C["frozen"]}


def da_condv(cell, s, proto="DA"):
    """per-split, mean over the five denoisers of a protocol pipe (skip nan den)."""
    vals = [fc.split_val(cell, s, f"{proto}_{d}", "all") for d in DEN]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals))


def condv(cell, s, item):
    lab, pipe, key = item
    if pipe == "DA":
        return da_condv(cell, s)
    return fc.split_val(cell, s, pipe, key)


fig, axes = plt.subplots(4, 2, figsize=(fc.TEXT_W, 7.2), sharex=True)
handles = None
for r, (t, p) in enumerate(ORDER):
    for c, clf in enumerate(CLFS):
        ax = axes[r][c]
        cell = (t, p, clf)
        sps = fc.splits_of(cell)
        X = np.arange(len(CONDS))
        # per-split thin trajectories clean->raw->DA
        for s in sps:
            traj = [condv(cell, s, it) for it in CONDS]
            if np.any(np.isnan(traj)):
                continue
            ax.plot(X, traj, color="0.72", lw=0.35, alpha=0.45, zorder=1)
        # IQR band for crowded regimes
        for i, item in enumerate(CONDS):
            v = np.array([condv(cell, s, item) for s in sps], float)
            v = v[~np.isnan(v)]
            lo, hi = np.percentile(v, [25, 75])
            ax.fill_between([i - 0.26, i + 0.26], lo, hi, color=CC[item[0]], alpha=0.20, lw=0)
        # mean markers
        m_all = []
        for i, item in enumerate(CONDS):
            v = np.array([condv(cell, s, item) for s in sps], float)
            v = v[~np.isnan(v)]
            m = v.mean()
            m_all.append(m)
            ax.plot(i, m, "o", ms=4.4, color=CC[item[0]], mec="white", mew=0.4, zorder=5)
        # 5-denoiser DA endpoints
        xj = 2 + 0.02 * np.arange(len(DEN)) - 0.04
        for d, xx in zip(DEN, xj):
            v = np.array([fc.split_val(cell, s, f"DA_{d}", "all") for s in sps], float)
            v = v[~np.isnan(v)]
            ax.plot(xx, v.mean(), "^", ms=3.4, color=fc.DEN_COLOR[d], mec="none", zorder=6)
        ax.set_xlim(-0.5, len(CONDS) - 0.5 + 0.2)
        ch = fc.CHANCE[t]
        ax.axhline(ch, color="k", ls=":", lw=0.7, alpha=0.7)
        allv = [condv(cell, s, it) for s in sps for it in CONDS]
        lo_y = min(allv + [ch]); hi_y = max(allv)
        ax.set_ylim(max(0, lo_y - 4), hi_y + 4)
        if r == 0:
            ax.set_title(f"{fc.clf_label(clf)}   $n={len(sps)}$", fontsize=8.5)
        if c == 0:
            ax.set_ylabel(f"{fc.TASK_SHORT[t]} · {fc.PAR_SHORT[p]}\nBA (%)", fontsize=8)
        if r == 3:
            ax.set_xticks(X)
            ax.set_xticklabels([it[0] for it in CONDS], fontsize=6.8)
        # recovery annotation (DA 5-den mean vs raw)
        raw = np.array([condv(cell, s, ("raw noisy", "frozen_raw", "all")) for s in sps], float)
        da_ = np.array([da_condv(cell, s) for s in sps], float)
        m = (da_ - raw).mean()
        ax.text(1.0, hi_y + 1.4, f"$\\Delta_{{DA}}$ = {m:+.1f} pp",
                fontsize=6.6, color=fc.C["frozen"], ha="left")
        if r == 0 and c == 0:
            handles = [plt.Line2D([0], [0], marker="^", ls="", ms=4, color=fc.DEN_COLOR[d],
                                  label=fc.DEN_SHORT[d] + f" ({fc.DEN_FULL[d]})") for d in DEN]
            handles += [plt.Line2D([0], [0], ls="-", color="0.72", label="individual split"),
                        plt.Line2D([0], [0], marker="o", ls="", ms=5, color=fc.C["frozen"], label="DA 5-den mean")]
            lg = ax.legend(handles=handles, loc="lower right", frameon=False, ncol=2, fontsize=6.4,
                           bbox_to_anchor=(1.02, -0.02))
fig.tight_layout(h_pad=0.8, w_pad=0.4)
fc.save(fig, "fig2_paired_strip", w=fc.TEXT_W, h=7.2)
