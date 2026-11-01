#!/usr/bin/env python3
"""Fig. 6  DA recovery broken down by artifact type and SNR, per regime.

Subject-level mean over {EEGNet, IFNet} x the five DA denoisers; %-points vs raw-noisy.
EMG/EOG dominate the recovered accuracy in BCIC; gains shrink monotonically with SNR everywhere.
"""
import numpy as np
import fig_common as fc
import matplotlib.pyplot as plt

fc.ieee_style()
ORDER = [("mi_bci", "cross_session"), ("mi_bci", "zero_cal"),
         ("openbmi_mi", "cross_session"), ("openbmi_mi", "zero_cal")]
RLAB = [("BCIC-IV-2a · cross-session  (n=9)", ("mi_bci", "cross_session")),
        ("BCIC-IV-2a · zero-calibration  (n=9)", ("mi_bci", "zero_cal")),
        ("OpenBMI · cross-session  (n=54)", ("openbmi_mi", "cross_session")),
        ("OpenBMI · zero-calibration  (n=5)", ("openbmi_mi", "zero_cal"))]
DA_PIPES = [f"DA_{d}" for d in fc.DENOISERS]
# SNR severity ramp: darkest = most severe (-5 dB)
SNRCOL = {snr: c for snr, c in zip(fc.SNRS, ["#1B4F72", "#4A90D9", "#C7E1F7"])}


def noise_recovery(t, p, nois, snr):
    """subject-level mean over classifiers & the five DA denoisers of (DA - raw) for one noise/snr."""
    d = []
    for s in fc.regime_splits(t, p):
        for clf in ("EEGNetRef", "IFNet"):
            cell = (t, p, clf)
            a = fc.get(cell, s, "frozen_raw", nois, snr)
            b = float(np.mean([fc.get(cell, s, pl, nois, snr) for pl in DA_PIPES]))
            d.append((b - a) * 100)
    return float(np.mean(d))


fig, axes = plt.subplots(2, 2, figsize=(fc.TEXT_W, 4.6))
for ax, (ttl, (t, p)) in zip(axes.flat, RLAB):
    x = np.arange(len(fc.NOISES)); w = 0.26
    for i, snr in enumerate(fc.SNRS):
        vals = [noise_recovery(t, p, nois, snr) for nois in fc.NOISES]
        ax.bar(x + (i - 1) * w, vals, w, color=SNRCOL[snr], lw=0.5, ec="white",
               label=snr.replace("dB", " dB") if ax == axes[0, 0] else None)
    for i, nois in enumerate(fc.NOISES):
        m = np.mean([noise_recovery(t, p, nois, snr) for snr in fc.SNRS])
        ax.text(i, m + 0.6, f"{m:+.1f}", ha="center", fontsize=5.8, color="0.3")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([fc.NOISE_LABEL[n] for n in fc.NOISES], fontsize=7)
    ax.set_ylim(-1.5, 17)
    ax.set_title(ttl, fontsize=7.5)
    if ax in (axes[1, 0], axes[1, 1]):
        ax.set_xlabel("artifact type", fontsize=7.5)
    if ax in (axes[0, 0], axes[1, 0]):
        ax.set_ylabel("DA recovery (pp)", fontsize=7.5)
axes[0, 0].legend(frameon=False, fontsize=6.4, ncol=3, loc="upper right")
fig.suptitle("DA recovery by artifact type and injected SNR (mean over classifiers and the five DA denoisers)",
             fontsize=8.5, y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fc.save(fig, "fig6_noise_detail", w=fc.TEXT_W, h=4.6)
