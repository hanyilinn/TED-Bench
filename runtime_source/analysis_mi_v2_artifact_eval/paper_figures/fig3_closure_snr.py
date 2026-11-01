#!/usr/bin/env python3
"""Fig. 3  Effect decomposition & closure (a) and recovery vs SNR (b).

Subject-level: per-split, mean over {EEGNet, IFNet}; DA/frozen recoveries are the
mean over the five denoisers.  Error bars = bootstrap 95% CI over splits.
** = Holm-significant in the (m=3, testable-regime) recovery claim family.
"""
import numpy as np
import fig_common as fc
import matplotlib.pyplot as plt

fc.ieee_style()
ORDER = [("mi_bci", "cross_session"), ("mi_bci", "zero_cal"),
         ("openbmi_mi", "cross_session"), ("openbmi_mi", "zero_cal")]
# regime hues (independent of the five denoiser colours used elsewhere)
RC = {("mi_bci", "cross_session"): "#1565C0", ("mi_bci", "zero_cal"): "#6FB1E8",
      ("openbmi_mi", "cross_session"): "#B2308A", ("openbmi_mi", "zero_cal"): "#ED7D9E"}
RLAB = {("mi_bci", "cross_session"): "BCIC · CS", ("mi_bci", "zero_cal"): "BCIC · zero-cal",
        ("openbmi_mi", "cross_session"): "OpenBMI · CS", ("openbmi_mi", "zero_cal"): "OpenBMI · zero-cal"}
DEN = fc.DENOISERS
DA_PIPES = [f"DA_{d}" for d in DEN]
FROZEN_PIPES = [f"frozen_{d}" for d in DEN]
TESTABLE = [o for o in ORDER if o != ("openbmi_mi", "zero_cal")]


def regime_deltas(t, p, pipesA, pipesB, key="all"):
    """subject-level per-split mean over classifiers & given denoiser pipes of (B - A) at key."""
    out = []
    for s in fc.regime_splits(t, p):
        d = []
        for clf in ("EEGNetRef", "IFNet"):
            for pb in pipesB:
                for pa in pipesA:
                    va = fc.split_val((t, p, clf), s, pa, key)
                    vb = fc.split_val((t, p, clf), s, pb, key)
                    if not (np.isnan(va) or np.isnan(vb)):
                        d.append(vb - va)
        out.append(float(np.mean(d)))
    return np.array(out)


def regime_clean_raw(t, p):
    cl = []; rw = []
    for s in fc.regime_splits(t, p):
        cl.append(float(np.mean([fc.split_val((t, p, c), s, "frozen_raw", "clean") for c in ("EEGNetRef", "IFNet")])))
        rw.append(float(np.mean([fc.split_val((t, p, c), s, "frozen_raw", "all") for c in ("EEGNetRef", "IFNet")])))
    return np.array(cl), np.array(rw)


def da_rec_vec(t, p):
    return regime_deltas(t, p, ["frozen_raw"], DA_PIPES)


fig = plt.figure(figsize=(fc.TEXT_W, 3.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.28)

# Holm q for DA recovery across the three testable regimes (3a)
da_vecs = {o: da_rec_vec(*o) for o in ORDER}
qs_da = dict(zip(TESTABLE, fc.holm([fc.wilcox_p(da_vecs[o]) for o in TESTABLE])))

# ---------- (a) degradation vs recovery, with closure ----------
ax = fig.add_subplot(gs[0])
x = np.arange(len(ORDER)); w = 0.26
deg = []
for (t, p) in ORDER:
    cl, rw = regime_clean_raw(t, p)
    deg.append((cl - rw).mean())
for i, o in enumerate(ORDER):
    (t, p) = o
    dda = da_vecs[o]
    dci = fc.err_ci(dda)
    dfr = regime_deltas(t, p, ["frozen_raw"], FROZEN_PIPES)
    fci = fc.err_ci(dfr)
    ax.bar(x[i] - w, deg[i], w, color="none", edgecolor="0.25", hatch="///", lw=0.7, label="degradation" if i == 0 else None)
    ax.bar(x[i], dda.mean(), w, color=RC[o], alpha=0.9,
           yerr=[[max(0, dda.mean() - dci[0])], [dci[1] - dda.mean()]],
           error_kw=dict(lw=0.6, capsize=2), label="DA recovery (5-den mean)" if i == 0 else None)
    ax.bar(x[i] + w, dfr.mean(), w, color=RC[o], alpha=0.35, ec=RC[o], lw=0.6,
           yerr=[[max(0, dfr.mean() - fci[0])], [fci[1] - dfr.mean()]],
           error_kw=dict(lw=0.6, capsize=2), label="frozen + den. recovery" if i == 0 else None)
    closure = dda.mean() / max(0.001, deg[i]) * 100
    ax.text(x[i], dda.mean() + 0.9, f"{closure:.0f}%", ha="center", fontsize=6.6, fontweight="bold")
    if o in TESTABLE:
        pstar = "$**$" if qs_da[o] < 0.05 else ("$*$" if fc.wilcox_p(dda) < 0.05 else "")
        ax.text(x[i], dda.mean() + 3.2, pstar, ha="center", fontsize=8, color="0.2")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x); ax.set_xticklabels([RLAB[o] for o in ORDER], fontsize=6.8, rotation=18)
ax.set_ylabel("accuracy (pp)")
ax.set_ylim(-4, 27)
ax.legend(loc="upper right", frameon=False, fontsize=6.2, ncol=1)
ax.set_title("(a) Noise loss vs. recovered accuracy", fontsize=8)
ax.text(0.99, 0.02, "closure  =  DA recovery / degradation", transform=ax.transAxes,
        ha="right", fontsize=6.2, color="0.3")

# ---------- (b) recovery vs SNR ----------
ax = fig.add_subplot(gs[1])
for o in ORDER:
    (t, p) = o
    da = [regime_deltas(t, p, ["frozen_raw"], DA_PIPES, k).mean() for k in fc.SNRS]
    fr = [regime_deltas(t, p, ["frozen_raw"], FROZEN_PIPES, k).mean() for k in fc.SNRS]
    lab = RLAB[o]
    ax.plot(fc.SNRS, da, "-o", color=RC[o], lw=1.3, ms=3.4, label=lab)
    ax.plot(fc.SNRS, fr, "--s", color=RC[o], lw=0.9, ms=2.6, mfc="white")
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("recovery vs. raw noisy (pp)")
ax.set_xlabel("injected-noise SNR (dB)")
ax.set_ylim(-4, 16)
ax.set_title("(b) Recovery is largest at low SNR and shrinks toward +5 dB", fontsize=8)
ax.plot([], [], "ks--", mfc="white", label="frozen + test-time denoiser")
h, l = ax.get_legend_handles_labels()
ax.legend(h, l, frameon=False, fontsize=6.2, loc="center left")
ax.text(-3.5, -3.4, "same colour = regime", fontsize=6.0, color="0.35")

fc.save(fig, "fig3_closure_snr", w=fc.TEXT_W, h=3.6)
