#!/usr/bin/env python3
"""Fig. 1  Study design / protocol schematic (double-column), 5 denoisers.

A denoiser \psi is a frozen pretrained network \psi \in {EEGDnet, EEGIFNet,
SimpleCNN, ResCNN, CT-DCENet}; every protocol box is drawn as a *set* over the
five networks rather than one box per denoiser (17 pipelines in total).
"""
import fig_common as fc
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fc.ieee_style()
fig, ax = plt.subplots(figsize=(fc.TEXT_W, 2.9))
ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")

def box(x, y, w, h, text, fc_c="white", ec="k", fs=6.6, lw=0.7, bold=False):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                       fc=fc_c, ec=ec, lw=lw)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal")

def arrow(x1, y1, x2, y2, **kw):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                        lw=0.8, color="0.25", shrinkA=0, shrinkB=0, **kw)
    ax.add_patch(a)

PSI = "EEGDnet · EEGIFNet · SimpleCNN · ResCNN · CT-DCENet"
PSI_SHORT = "EEGD · EEGIF · S-CNN · R-CNN · CT-DCN"

# ---------------- data + contamination (top) ----------------
box(2, 34, 20, 6, r"Clean MI-EEG trials\nBCIC-IV-2a (4-cl) / OpenBMI SM20 (2-cl)",
    fc_c="#E8F6EE", ec=fc.C["clean"], bold=True)
box(30, 34, 26, 6, "Contaminated test trials\n4 artifacts (ECG/EMG/EOG/motion)\n× SNR −5 / 0 / +5 dB",
    fc_c="#FBF0F2", ec="#C45", fs=6.2)
arrow(22, 37, 30, 37)
ax.text(26, 38.2, "mix at SNR", ha="center", fontsize=6)

# ---------------- training protocols (3 columns) ----------------
ax.text(17, 31.8, "A. Training protocols (per split)", fontsize=7.5, weight="bold", ha="center")
cols = [dict(cx=6, lab="P1 · frozen_clean", intext="clean trials", inec=fc.C["clean"],
             mid="classifier\nEEGNet / IFNet", out="θ_frozen", note="no noise in training"),
        dict(cx=37, lab="P2 · noise_augmented", intext="noisy trials\n(rand. artifact×SNR)", inec="#C45",
             mid="classifier\nEEGNet / IFNet", out="θ_aug", note="noise data-augmentation"),
        dict(cx=68, lab="P3 · denoiser_aware", intext="noisy trials", inec="#C45",
             mid="denoiser ψ\n(5 networks)", out="classifier\nEEGNet / IFNet",
             note=f"ψ in the training loop;\none classifier per ψ")]
for co in cols:
    cx = co["cx"]; w = 24
    ax.text(cx + w / 2, 30.2, co["lab"], fontsize=7, weight="bold", ha="center")
    y = 19.0
    inec = co["inec"]
    box(cx, y + 8.5, w, 4.6, co["intext"], fc_c="#FFFFFF", ec=inec, fs=6)
    box(cx, y, w, 4.6, co["mid"], fc_c="#FFFFFF", ec=inec, fs=6)
    arrow(cx + w / 2, y + 8.3, cx + w / 2, y + 5.0)
    ax.text(cx + w / 2, 23.8, "learn", fontsize=6, color="0.3")
    arrow(cx + w / 2, y + 4.4, cx + w / 2, y + 0.6)
    ax.text(cx + w / 2, 16.0, co["note"], fontsize=5.8, color="0.45", ha="center")

# ---------------- denoiser gallery ---------------
ax.text(50, 15.2, f"Frozen denoiser bank  $\\psi\\in\\{{5\\}}$:  {PSI}",
        fontsize=7.2, weight="bold", ha="center")
# ---------------- evaluation (bottom) ----------------
ax.text(50, 13.2, "B. Evaluation — the same held-out trials through every pipeline (17 total)",
        fontsize=7.5, weight="bold", ha="center")
box(2, 5.6, 22, 5.4, "clean\ninput", ec=fc.C["clean"], fs=6.4)
box(27, 5.6, 22, 5.4, "raw noisy\ninput", ec="#C45", fs=6.4)
box(52, 5.6, 46, 5.4, r"$\psi(x)$, $\psi \in \{$" + PSI_SHORT + r"$\}$", ec=fc.C["frozen"], fs=6.8, bold=True)
arrow(24, 8.3, 27, 8.3)
ax.text(25.5, 9.0, "noise", fontsize=5.8, ha="center")
# three protocol pipelines
pl = [("P1 · frozen θ", "test-time denoise\nraw · +ψ(x)  (5 pipes)", "#EAF2FB"),
      ("P2 · aug θ", "test-time denoise\nraw · +ψ(x)  (5 pipes)", "#F3EDFB"),
      ("P3 · DA(ψ)", "classifier trained\nper ψ → ψ(x)  (5 pipes)", "#FFF4DF")]
n = len(pl); w = 26; gap = (100 - 2 * 2 - n * w) / (n - 1)
for i, (lab, sub, col) in enumerate(pl):
    x = 2 + i * (w + gap)
    box(x, 0.0, w, 5.0, lab + "\n" + sub, fc_c=col, ec=fc.C["black"], fs=6.1)
arrow(70, 5.6, 70, 5.2)   # denoised input reaches pipelines (visual anchor)
ax.text(82, 5.2, "→ BA %", fontsize=7, color="0.2")

# legend strip for protocol colours
ax.plot([2, 4.6], [14.3, 14.3], lw=6, color="#EAF2FB"); ax.text(5.0, 14.3, "P1 frozen", fontsize=6.3, va="center")
ax.plot([16, 18.6], [14.3, 14.3], lw=6, color="#F3EDFB"); ax.text(19.0, 14.3, "P2 augmented", fontsize=6.3, va="center")
ax.plot([32, 34.6], [14.3, 14.3], lw=6, color="#FFF4DF"); ax.text(35.0, 14.3, "P3 denoiser-aware", fontsize=6.3, va="center")

fc.save(fig, "fig1_schematic", w=fc.TEXT_W, h=2.9)
