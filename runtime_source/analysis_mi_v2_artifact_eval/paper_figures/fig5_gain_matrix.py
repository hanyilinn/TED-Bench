#!/usr/bin/env python3
"""Fig. 5  Recovery-gain matrix: accuracy gain vs raw-noisy input (pp) per pipeline x cell.

Rows = 8 (dataset-regime x classifier) cells, columns = 17 pipelines grouped by
training protocol:  frozen x 5 denoisers | aug_raw + aug x 5 | DA x 5.
Every cell is a subject-level paired delta vs the frozen_raw operating point
(mean over splits), so the three protocol blocks are directly comparable.
Protocol block headers sit ABOVE the matrix (they must not live in the axis
space below the heatmap, which squeezed the axis to a thin strip); each column
is labelled with the denoiser FULL name below the matrix.
Diverging colour scale; cell text = mean gain, `*` = per-cell paired
Wilcoxon p<0.05 (uncorrected, descriptive layer).
"""
import numpy as np
import fig_common as fc
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

fc.ieee_style()
ORDER = [(t, p, c) for t in ["mi_bci", "openbmi_mi"] for p in ["cross_session", "zero_cal"]
         for c in ["EEGNetRef", "IFNet"]]
FROZEN = [f"frozen_{d}" for d in fc.DENOISERS]
AUG = [f"aug_{d}" for d in fc.DENOISERS]
DA = [f"DA_{d}" for d in fc.DENOISERS]
COLS = FROZEN + ["aug_raw"] + AUG + DA
BLOCKS = [("frozen + test-time denoise", FROZEN),
          ("noise-augmented (+test-time denoise)", ["aug_raw"] + AUG),
          ("denoiser-aware training", DA)]


def col_label(p):
    """single-line x label: denoiser full name (or 'raw' for the aug_raw column)."""
    _, den = p.split("_", 1)
    if den == "raw":
        return "raw"
    return fc.DEN_FULL[den]


CLAB = [col_label(p) for p in COLS]
ROWL = [f"{fc.TASK_S[t]} {fc.PAR_S[p]} · {fc.clf_label(c)}" for (t, p, c) in ORDER]

V = np.zeros((len(ORDER), len(COLS))); SIG = np.zeros_like(V, bool)
for i, cell in enumerate(ORDER):
    raw = fc.cell_vec(cell, "frozen_raw", "all")
    for j, pipe in enumerate(COLS):
        d = fc.cell_vec(cell, pipe, "all") - raw
        V[i, j] = d.mean()
        SIG[i, j] = fc.wilcox_p(d) < 0.05

fig, ax = plt.subplots(figsize=(fc.TEXT_W, 3.55))
norm = TwoSlopeNorm(vmin=-4, vcenter=0, vmax=12)
cmap = plt.cm.RdBu_r.copy(); cmap.set_bad("0.92")
im = ax.imshow(V, cmap=cmap, norm=norm, aspect="auto")

# protocol block headers ABOVE the matrix + block separators
NC, NR = len(COLS), len(ORDER)
ax.set_ylim(-0.55, NR - 0.5 + 1.05)          # reserve a header band above the top row
ax.set_xlim(-0.5, NC - 0.5)
yhead = NR - 0.5 + 0.72                       # header baseline inside the band
xpos = 0
for name, pipes in BLOCKS:
    start = xpos
    x0 = start - 0.5; x1 = start + len(pipes) - 0.5
    ax.axvline(x0, color="k", lw=0.9)
    xc = start + (len(pipes) - 1) / 2.0
    ax.text(xc, yhead, name, ha="center", va="center", fontsize=6.8, weight="bold")
    xpos += len(pipes)
ax.axvline(len(COLS) - 0.5, color="k", lw=0.9)

ax.set_xticks(np.arange(len(COLS)))
xt = ax.set_xticklabels(CLAB, fontsize=5.2)
ax.set_yticks(np.arange(len(ORDER))); ax.set_yticklabels(ROWL, fontsize=6.4)
ax.set_xticks(np.arange(len(COLS) + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(len(ORDER) + 1) - 0.5, minor=True)
ax.grid(which="minor", color="white", lw=0.9)
ax.tick_params(which="minor", length=0)
for i in range(len(ORDER)):
    for j in range(len(COLS)):
        ax.text(j, i, f"{V[i, j]:+.1f}{'*' if SIG[i, j] else ''}", ha="center", va="center",
                fontsize=5.2, color="white" if abs(V[i, j]) > 6 else "0.12")
cbar = fig.colorbar(im, ax=ax, fraction=0.020, pad=0.015)
cbar.set_label("gain vs. raw-noisy (pp)", fontsize=7)
cbar.ax.tick_params(labelsize=6)
ax.set_title("Recovery gain per cell and pipeline (all-noisy; * per-cell paired p<0.05)",
             fontsize=8, loc="left")
fig.tight_layout()
fc.save(fig, "fig5_gain_matrix", w=fc.TEXT_W, h=3.55)
