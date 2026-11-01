#!/usr/bin/env python3
"""Fig. 4  Peer ranking of the five denoisers (flagship).

Three rows of four panels (regimes as columns):
  (a) DA  —  recovery of the five denoisers under denoiser-aware training
  (b) frozen  —  recovery of the five denoisers applied at test time to the
                 frozen classifier (robustness operating point)
  (c) signal domain  —  mean CC vs RRMSE of the denoiser output per regime

Units: pp vs the raw-noisy operating point (frozen_raw for both protocols).
Within each (regime, protocol) panel the five denoisers are ranked best-first
(top = best); the best denoiser's tick label is bold.  ** = Holm-significant
vs the regime best (family of 4 challengers within the panel), * = raw
two-sided Wilcoxon p<0.05.  OpenBMI zero-cal (n=5) is descriptive only.

Left margin: the three vertical row labels ((a)/(b)/(c)) are drawn with
rotation_mode="anchor" so they are truly centred on their panel row and never
bleed into a neighbour; the ranking panels carry the denoiser FULL names as
coloured y tick labels.  Row (c) dots are identified by colour via the shared
top legend (full names), which removes the colliding per-point labels.
"""
import numpy as np
import fig_common as fc
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

fc.ieee_style()
ORDER = [("mi_bci", "cross_session"), ("mi_bci", "zero_cal"),
         ("openbmi_mi", "cross_session"), ("openbmi_mi", "zero_cal")]
TESTABLE = [o for o in ORDER if o != ("openbmi_mi", "zero_cal")]
DEN = fc.DENOISERS
COL_TITLE = {("mi_bci", "cross_session"): "BCIC · CS", ("mi_bci", "zero_cal"): "BCIC · zero-cal",
             ("openbmi_mi", "cross_session"): "OpenBMI · CS", ("openbmi_mi", "zero_cal"): "OpenBMI · zero-cal"}
# short enough (<= ~30 ch) that the three rotated labels never reach the next row
ROW_LAB = ["(a)  DA recovery · pp vs raw",
           "(b)  Frozen recovery · pp vs raw",
           "(c)  Signal CC vs RRMSE"]


def set_inner_xticks(ax, lo, hi, nb=4):
    """Place 'nice' x ticks strictly INSIDE [lo, hi] so no label overflows the
    panel edge and collides with the neighbouring column's overhanging ticks."""
    span = hi - lo
    raw = span / max(1, nb)
    mag = 10 ** np.floor(np.log10(max(raw, 1e-9)))
    step = None
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= raw - 1e-9:
            step = m * mag
            break
    if step is None:
        step = 10 * mag
    t0 = np.ceil(lo / step) * step
    ts = np.arange(t0, hi + 1e-9, step)
    ts = ts[(ts >= lo + 0.02 * span) & (ts <= hi - 0.02 * span)]
    ax.set_xticks(ts)


def sig_means(t, p, metric):
    """per-denoiser mean of a signal-domain metric across the regime's conditions."""
    vals = {d: [] for d in DEN}
    for r in fc.QUAL_ROWS:
        if r["task"] == t and r["paradigm"] == p:
            vals[r["denoiser"]].append(float(r[metric]))
    return {d: (float(np.mean(v)) if v else np.nan) for d, v in vals.items()}


def draw_rec(ax, t, p, proto):
    """ranking strip: best denoiser at the top (full-name coloured y ticks),
    Holm stars vs best, numeric value right of each dot."""
    order, recs = fc.rank_recovery(t, p, proto)
    testable = (t, p) in TESTABLE
    best = order[0]
    p_raw = {d: fc.wilcox_p(recs[d] - recs[best]) for d in order[1:]}
    qv = {d: q for d, q in zip(order[1:], fc.holm([p_raw[d] for d in order[1:]]))} if testable else {}
    m = len(order)
    xmax = 0.0
    for i, d in enumerate(order):
        v = recs[d]
        mm = float(v.mean()); lo, hi = fc.err_ci(v)
        y = m - 1 - i
        xmax = max(xmax, hi)
        isbest = d == best
        ax.errorbar(mm, y, xerr=[[mm - lo], [hi - mm]], fmt="o", ms=5.0 if isbest else 3.9,
                    color=fc.DEN_COLOR[d], mec="white", mew=0.5, lw=0.8, capsize=1.8,
                    elinewidth=0.7, zorder=3)
        star = ""
        if d != best and testable:
            star = fc.stars(p_raw[d], qv.get(d, 1.0))
        ax.text(mm + 0.6, y, f"{mm:+.1f}{star}", ha="left", va="center", fontsize=5.6,
                color=fc.DEN_COLOR[d], weight="bold" if isbest else "normal")
    ax.axvline(0, color="0.45", lw=0.5, ls=":")
    lo_all = min(0.0, min(r.min() for r in recs.values()))
    span = xmax - lo_all
    ax.set_xlim(lo_all - 0.6, xmax + max(1.0, 0.30 * span))
    set_inner_xticks(ax, *ax.get_xlim())
    ax.set_ylim(-0.5, m - 0.5)
    ax.set_yticks(range(m))
    ax.set_yticklabels([fc.DEN_FULL[order[i]] for i in range(m)], fontsize=5.7)
    for i, d in enumerate(order):
        ax.get_yticklabels()[i].set_color(fc.DEN_COLOR[d])
        if d == best:
            ax.get_yticklabels()[i].set_fontweight("bold")
    ax.tick_params(axis="x", labelsize=5.2)
    ax.grid(axis="y", color="0.88", lw=0.4, ls=":")
    ax.set_axisbelow(True)


# -------- layout: dedicated left gutter for the rotated row labels, so they
# can never touch the first column's y tick labels or each other ------------
fig = plt.figure(figsize=(fc.TEXT_W, 5.5))
gs = fig.add_gridspec(3, len(ORDER), height_ratios=[1.0, 1.0, 0.95], hspace=0.62,
                      wspace=0.80, top=0.89, bottom=0.055, left=0.105, right=0.985)
axes = [[fig.add_subplot(gs[r, c]) for c in range(len(ORDER))] for r in range(3)]

# column (regime) headers on the top row only
for c, (t, p) in enumerate(ORDER):
    n = len(fc.regime_splits(t, p))
    axes[0][c].set_title(f"{COL_TITLE[(t, p)]}  (n={n})", fontsize=7.4)

for c, (t, p) in enumerate(ORDER):
    draw_rec(axes[0][c], t, p, "DA")
    draw_rec(axes[1][c], t, p, "frozen")

# (c) signal domain: mean CC vs RRMSE per denoiser and regime (colour-coded,
# identified via the shared top legend -- no per-point labels to collide)
for c, (t, p) in enumerate(ORDER):
    ax = axes[2][c]
    cc = sig_means(t, p, "CC_mean"); rm = sig_means(t, p, "RRMSE_mean")
    for d in DEN:
        if np.isnan(cc[d]):
            continue
        ax.plot(cc[d], rm[d], "o", ms=5.2, color=fc.DEN_COLOR[d], mec="white", mew=0.4, zorder=3)
    xs = [cc[d] for d in DEN if not np.isnan(cc[d])]; ys = [rm[d] for d in DEN if not np.isnan(rm[d])]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    pad = 0.05
    ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y1 + pad, y0 - pad)   # RRMSE inverted
    ax.set_xticks([round(x, 1) for x in np.linspace(x0 - pad, x1 + pad, 3)])
    ax.set_yticks([round(x, 1) for x in np.linspace(y0 - pad, y1 + pad, 3)])
    ax.tick_params(labelsize=4.8)
    if c == 0:
        ax.set_xlabel("CC", fontsize=5.8)
        ax.set_ylabel("RRMSE", fontsize=5.8)
        ax.text(0.02, 0.03, "higher CC & lower RRMSE is better",
                transform=ax.transAxes, fontsize=4.8, color="0.4")

# shared denoiser legend (full names + colours) across the very top
handles = [Line2D([0], [0], marker="o", ms=5.0, ls="none", color=fc.DEN_COLOR[d],
                  mec="white", mew=0.5, label=fc.DEN_FULL[d]) for d in DEN]
fig.legend(handles=handles, ncol=len(DEN), frameon=False, fontsize=6.8,
           loc="upper center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.5, columnspacing=1.6)

# row labels along the left margin -- anchor mode: centred on the panel row and
# never rotated out of the gutter
fig.canvas.draw()  # resolve axes positions before measuring
for r in range(3):
    p = axes[r][0].get_position()
    y = (p.y0 + p.y1) / 2
    fig.text(0.021, y, ROW_LAB[r], rotation=90, ha="center", va="center",
             rotation_mode="anchor", fontsize=6.8)

fc.save(fig, "fig4_headtohead", w=fc.TEXT_W, h=5.5)
