#!/usr/bin/env python3
"""Generate the paper tables (LaTeX + Markdown) into paper_figures/out/ (5 denoisers).

T1 setup (static) | T2 full 17-pipe main BA per cell, 3 protocol sub-panels |
T3 effect decomposition + ranking (main chart in tabular form) + protocol |
T4 per-SNR recovery (5-den mean) | T5 signal-domain quality (5 denoisers) + win matrix.

All statistics are recomputed from fig_common primitives (single loader & stat
code path), so the numbers agree with paper_main_table_mi_v2.py by construction.
"""
import os, csv
import numpy as np
import fig_common as fc

OUT = fc.OUT
REGIMES = [("mi_bci", "cross_session"), ("mi_bci", "zero_cal"),
           ("openbmi_mi", "zero_cal"), ("openbmi_mi", "cross_session")]
CLFS = ("EEGNetRef", "IFNet")
DEN = fc.DENOISERS
SH = fc.DEN_SHORT
FULL = fc.DEN_FULL
TESTABLE = {("mi_bci", "cross_session"), ("mi_bci", "zero_cal"), ("openbmi_mi", "cross_session")}
KEYS = ["D", "I", "S", "R", "C"]                       # den short ticker columns
KEY_OF = {d: k for d, k in zip(DEN, KEYS)}


def fmt(v, nd=1):
    return f"{v:.{nd}f}"


def fmtpp(v, nd=1):
    return f"{v:+.{nd}f}"


def rgname(r, tilde=False):
    s = f"{fc.TASK_S[r[0]]} {fc.PAR_S[r[1]]}"
    return s.replace(" ", "~") if tilde else s


def reg_vec(t, p, pipe, key="all"):
    """per-split accuracy (%), mean over the two classifier backbones."""
    return np.array([float(np.mean([fc.split_val((t, p, c), s, pipe, key) for c in CLFS]))
                     for s in fc.regime_splits(t, p)])


def den_rec_vec(t, p, proto, den, key="all"):
    return fc.recovery_deltas(t, p, proto, den, CLFS, key)


def proto_mean_rec(t, p, proto, key="all"):
    return np.mean([den_rec_vec(t, p, proto, d, key) for d in DEN], axis=0)


def regime_effects(t, p):
    clean = reg_vec(t, p, "frozen_raw", "clean").mean()
    raw = reg_vec(t, p, "frozen_raw", "all").mean()
    da_rec = proto_mean_rec(t, p, "DA")
    fr_rec = proto_mean_rec(t, p, "frozen")
    deg = clean - raw
    da_all = raw + da_rec.mean()
    return dict(n=len(fc.regime_splits(t, p)), clean=clean, raw=raw, deg=deg,
                da_rec=da_rec, fr_rec=fr_rec, resid=clean - da_all,
                closure=(da_rec.mean() / deg * 100 if deg > 1 else float("nan")))


def ranking(t, p, proto):
    """regime-best recovery order; per-den recovery vectors; Holm q of the 4
    challengers vs the best.  returns (best, order, {den: vector}, {den: q})."""
    rec = {d: den_rec_vec(t, p, proto, d) for d in DEN}
    order = sorted(DEN, key=lambda d: rec[d].mean(), reverse=True)
    best = order[0]
    qs = fc.holm([fc.paired_stats(rec[best] - rec[d])["p_w"] for d in order[1:]])
    qmap = {d: q for d, q in zip(order[1:], qs)}
    qmap[best] = float("nan")
    return best, order, rec, qmap


def _sig(q):
    return q is not None and not np.isnan(q) and q < 0.05


def qstar(p, q):
    return "$^{**}$" if _sig(q) else ("$^{*}$" if p < 0.05 else "")


def mstar(p, q):
    return "**" if _sig(q) else ("*" if p < 0.05 else "")


def wboth(path, txt):
    with open(path, "w") as f:
        f.write(txt)


# =============================== TABLE 1 (static) =============================
T1_MD = f"""# Table 1 — Experimental design

| Factor | Setting |
|---|---|
| Datasets | BCIC-IV-2a (4-class, 9 subjects) · OpenBMI SM20 (2-class, 20 channels) |
| Transfer paradigms | cross-session (within-subject, across recording sessions); zero-calibration / cross-subject (leave-subject-out folds: BCIC 9, OpenBMI 5) |
| Classifier backbones | EEGNet, IFNet (identical for every protocol × denoiser cell) |
| Denoisers | EEGDnet, EEGIFNet, SimpleCNN, ResCNN, CT-DCENet (frozen pretrained checkpoints) |
| Training protocols | P1 frozen\\_clean · P2 noise\\_augmented · P3 denoiser\\_aware |
| Test pipelines | raw; + each of the 5 denoisers at test time; DA(each denoiser) — 17 pipelines |
| Noise injection | 4 artifact types (ECG, EMG, EOG, motion) × SNR {{−5, 0, +5}} dB, injected at test time |
| Evaluation | balanced accuracy (%) on identical held-out trials within each split; comparisons paired per split |
| Effect metrics | degradation δ = clean−raw · recovery ρ = denoised−raw · closure η = ρ/δ · residual = clean−denoised |
| Statistical unit | subject (cross-session) / fold (zero-calibration); n = 9, 9, 5, 54 |
"""
T1_TEX = r"""% Table 1 -- Experimental design
\begin{table}[t]
\centering
\caption{\textbf{Experimental design.} All remedies are compared as per-split paired differences
on identical held-out trials.}
\label{tab:setup}
\small
\begin{tabular}{ll}
\toprule
Factor & Setting \\
\midrule
Datasets & BCIC-IV-2a (4-class, 9 subj.); OpenBMI SM20 (2-class, 20 ch.) \\
Transfer & cross-session; zero-calibration (BCIC 9 folds, OpenBMI 5 folds) \\
Classifiers & EEGNet, IFNet (identical for every cell) \\
Denoisers & EEGDnet, EEGIFNet, SimpleCNN, ResCNN, CT-DCENet (pretrained) \\
Protocols & P1 frozen\_clean; P2 noise\_augmented; P3 denoiser\_aware \\
Pipelines & raw + each denoiser at test time; DA(each denoiser) --- 17 total \\
Noise & ECG, EMG, EOG, motion $\times$ SNR $-$5, 0, +5 dB \\
Metric & balanced accuracy (\%); paired per split \\
Unit, $n$ & subject (CS) / fold (zero-cal); $n=9,9,5,54$ \\
\bottomrule
\end{tabular}
\end{table}
"""


# =============================== TABLE 2 (main BA, 17 pipes) ===================
GROUPS = [("frozen + test-time", "frozen_raw", [f"frozen_{d}" for d in DEN]),
          ("noise-aug + denoise", "aug_raw", [f"aug_{d}" for d in DEN]),
          ("denoiser-aware (DA)", None, [f"DA_{d}" for d in DEN])]


def _t2_rows():
    """numeric single-grid rows: label, n, clean, then
    [frozen_raw, frozen×5, aug_raw, aug×5, DA×5] as 'mean±sd' strings."""
    rows = list(csv.DictReader(open(os.path.join(fc.ROOT, "paper_stats", "main_table_allnoisy.csv"))))
    out = []
    for r in rows:
        line = [f"{fc.TASK_S[r['task']]} {fc.PAR_S[r['paradigm']]} {r['classifier']}",
                r["n"], f"{float(r['clean']):.1f}"]
        for rawpipe, pipes in ((GROUPS[0][1], GROUPS[0][2]), (GROUPS[1][1], GROUPS[1][2]), (None, GROUPS[2][2])):
            if rawpipe:
                line.append(f"{float(r[rawpipe + '_all']):.1f}±{float(r[rawpipe + '_all_sd']):.1f}")
            for p in pipes:
                line.append(f"{float(r[p + '_all']):.1f}±{float(r[p + '_all_sd']):.1f}")
        out.append(line)
    return out


def _t2_bold(line):
    """set of column offsets (from the first pipe column = index 3) to bold: argmax
    of the mean over the five denoisers in each protocol block (raw baseline excluded)."""
    bold = set()
    col = 0
    for nraw, n5 in ((1, 5), (1, 5), (0, 5)):
        if nraw:
            col += nraw
        vals_block = [float(v.split("±")[0]) for v in line[3 + col: 3 + col + n5]]
        bold.add(col + int(np.argmax(vals_block)))
        col += n5
    return bold


def table2():
    flat = _t2_rows()
    g1 = ["frozen raw"] + [f"frozen +{SH[d]}" for d in DEN]
    g2 = ["aug raw"] + [f"aug +{SH[d]}" for d in DEN]
    g3 = [f"DA({SH[d]})" for d in DEN]
    hdr = "| cell | $n$ | clean | " + " | ".join(g1) + " | " + " | ".join(g2) + " | " + " | ".join(g3) + " |"
    sep = "|---|---:|---:|" + "---:|" * (6 + 6 + 5)
    md = ["# Table 2 — Balanced accuracy (%, all-noisy, mean ± std over splits)",
          "", "Full 17-pipeline grid, three protocol sub-panels (each starts from its raw-noisy baseline). "
              "Keys: " + ", ".join(f"{SH[d]}={FULL[d]}" for d in DEN) + ". Bold = best denoiser of the five within each protocol × cell.",
          "", hdr, sep]
    for line in flat:
        bold = _t2_bold(line)
        cells = []
        for ci, v in enumerate(line):
            cells.append(f"**{v}**" if ci >= 3 and (ci - 3) in bold else v)
        md.append("| " + " | ".join(cells) + " |")
    tex = [r"% Table 2 -- Main results", r"\begin{table*}[t]", r"\centering",
           r"\caption{\textbf{Main results.} Balanced accuracy (\%), all-noisy mean over the 4 artifact types "
           r"$\times$ 3 SNR levels $\pm$ std over splits. \emph{clean} = classifier on clean input; the three protocol "
           r"sub-panels start from their raw-noisy baseline and add each of the five denoisers; DA(d) has no raw baseline "
           r"(its raw operating point is the frozen raw column). "
           r"D=EEGDnet, I=EEGIFNet, S=SimpleCNN, R=ResCNN, C=CT-DCENet; bold = best of the five in that block.}",
           r"\label{tab:main}", r"\scriptsize",
           r"\begin{tabular}{@{}l r r " + " ".join(["r"] * 17) + r"@{}}", r"\toprule"]
    tex.append("cell & $n$ & clean & "
               "\\multicolumn{6}{c}{\\textbf{frozen + test-time}} & "
               "\\multicolumn{6}{c}{\\textbf{noise-aug + denoise}} & "
               "\\multicolumn{5}{c}{\\textbf{denoiser-aware (DA)}} \\\\")
    tex.append(" & & & raw & D & I & S & R & C & raw & D & I & S & R & C & D & I & S & R & C \\\\")
    tex.append(r"\midrule")
    for line in flat:
        bold = _t2_bold(line)
        out = [line[0].replace(" ", "~"), line[1], line[2]]
        for ci in range(3, len(line)):
            v = line[ci].replace("±", " $\\pm$ ")
            out.append(f"\\textbf{{{v}}}" if (ci - 3) in bold else v)
        tex.append(" & ".join(out) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    wboth(os.path.join(OUT, "table2_main.md"), "\n".join(md))
    wboth(os.path.join(OUT, "table2_main.tex"), "\n".join(tex))
    print("wrote table2_main")


# =============================== TABLE 3 ======================================
def table3():
    st = {r: regime_effects(*r) for r in REGIMES}
    rnk = {(r, proto): ranking(*r, proto) for r in REGIMES for proto in ("DA", "frozen")}
    # Holm q for the R_DA / R_frozen claims across the 3 testable regimes
    ps_da = [fc.paired_stats(st[r]["da_rec"])["p_w"] for r in TESTABLE]
    qs_da = {r: q for r, q in zip(TESTABLE, fc.holm(ps_da))}
    ps_fr = [fc.paired_stats(st[r]["fr_rec"])["p_w"] for r in TESTABLE]
    qs_fr = {r: q for r, q in zip(TESTABLE, fc.holm(ps_fr))}
    # protocol gains (5-den mean lift over frozen_raw)
    gains = {}
    for r in REGIMES:
        t, p = r
        gains[r] = {"DA": proto_mean_rec(t, p, "DA"),
                    "frozen": proto_mean_rec(t, p, "frozen"),
                    "aug": np.mean([fc.deltas_regime(t, p, "frozen_raw", f"aug_{d}", CLFS) for d in DEN], axis=0)}
    ps_p = [fc.paired_stats(gains[r]["DA"] - gains[r]["frozen"])["p_w"] for r in TESTABLE]
    qs_p = {r: q for r, q in zip(TESTABLE, fc.holm(ps_p))}

    # ---- 3a
    md = ["# Table 3 — Effect decomposition and paired significance (5 denoisers, all-noisy %)",
          "", "Subject level: per-split mean over {EEGNet, IFNet}; recovery and DA columns are the mean over the "
              "five denoisers. $p$ = two-sided paired Wilcoxon (exact for $n<6$); Holm $q$ within the three testable "
              "recovery claims (3a/3c) or the four within-regime challengers (3b); OpenBMI zero-calibration ($n{=}5$) "
              "is descriptive. CI = bootstrap 95%. $*$ $p<0.05$; $**$ Holm $q<0.05$.",
              "", "## Table 3a — Degradation, recovery, closure (5-den mean)", "",
              "| regime | $n$ | clean | raw | deg $\\delta$ | DA rec $\\rho$ | closure | residual | frozen rec |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in REGIMES:
        s = st[r]
        pv = fc.paired_stats(s["da_rec"])
        pv_fr = fc.paired_stats(s["fr_rec"])
        q = qs_da.get(r); qf = qs_fr.get(r)
        md.append(f"| {rgname(r)} | {s['n']} | {fmt(s['clean'])} | {fmt(s['raw'])} | {fmt(s['deg'],0)} | "
                  f"{fmtpp(s['da_rec'].mean())}{mstar(pv['p_w'], q)} | {fmt(s['closure'],0)}\\% | "
                  f"{fmt(s['resid'])} | {fmtpp(s['fr_rec'].mean())}{mstar(pv_fr['p_w'], qf)} |")
    # ---- 3b main ranking chart in tabular form
    md += ["", "## Table 3b — Within-regime denoiser ranking (recovery $\\rho$, pp; stars = vs regime best)",
           "", "Each cell = recovery $\\rho$ of that denoiser under the protocol; bold = regime best; $*$/ $**$ on a "
               "challenger = significantly below the best (paired Wilcoxon, Holm over the four challengers within the row).",
           "", "| regime | proto | $n$ | " + " | ".join(f"{SH[d]}={FULL[d]}" for d in DEN) + " |",
           "|---|---:|---:|" + "---:|" * 5]
    for r in REGIMES:
        for proto in ("DA", "frozen"):
            best, order, rec, qmap = rnk[(r, proto)]
            cells = []
            for d in DEN:
                pv = fc.paired_stats(rec[d])
                num = f"{rec[d].mean():+.1f}"
                star = mstar(pv["p_w"], qmap[d]) if d != best else ""
                cells.append(f"**{num}**{star}" if d == best else f"{num}{star}")
            md.append(f"| {rgname(r)} | {proto} | {st[r]['n']} | " + " | ".join(cells) + " |")
    # ---- 3c
    md += ["", "## Table 3c — Protocol ranking (5-den mean gain vs frozen raw; paired across splits)", "",
           "| regime | DA gain | frozen gain | aug gain | $\\Delta$ DA−frozen [95\\% CI] | $p$ / Holm $q$ |",
           "|---|---:|---:|---:|---:|---:|"]
    for r in REGIMES:
        g = gains[r]
        pv = fc.paired_stats(g["DA"] - g["frozen"])
        q = qs_p.get(r)
        qstr = mstar(pv["p_w"], q) if r in TESTABLE else "(desc)"
        md.append(f"| {rgname(r)} | {fmtpp(g['DA'].mean())} | {fmtpp(g['frozen'].mean())} | {fmtpp(g['aug'].mean())} | "
                  f"{fmtpp(pv['d'])} [{fmt(pv['lo'])},{fmt(pv['hi'])}] | {fc.fmt_p(pv['p_w'])} {qstr} |")
    # ---- tex
    tex = [r"% Table 3 -- Effect decomposition & significance", r"\begin{table*}[t]", r"\centering", r"\small",
           r"\caption{\textbf{Effect decomposition and paired significance (five denoisers).} all-noisy balanced "
           r"accuracy (\%); subject-level mean over EEGNet/IFNet; recovery and DA columns are the five-denoiser mean. "
           r"$p$: two-sided paired Wilcoxon (exact $n<6$); Holm $q$ within the three testable recovery claims "
           r"(3a, 3c) or the four within-regime challengers of a row (3b); the OpenBMI zero-calibration regime "
           r"($n{=}5$) is descriptive. $*$: $p<0.05$; $**$: Holm $q<0.05$. "
           r"D=EEGDnet, I=EEGIFNet, S=SimpleCNN, R=ResCNN, C=CT-DCENet.}", r"\label{tab:effects}"]
    tex += [r"\begin{tabular}{@{}l r r r r r r r r r@{}}", r"\toprule",
            r"regime & $n$ & clean & raw & $\delta$ & DA rec & closure & residual & frozen rec & best (DA) \\",
            r"\midrule"]
    for r in REGIMES:
        s = st[r]
        pv = fc.paired_stats(s["da_rec"]); q = qs_da.get(r)
        best_da = rnk[(r, "DA")][0]
        best_fr = rnk[(r, "frozen")][0]
        tex.append(f"{rgname(r, tilde=True)} & {s['n']} & {fmt(s['clean'])} & {fmt(s['raw'])} & "
                   f"{fmt(s['deg'],0)} & {fmt(s['da_rec'].mean())}{qstar(pv['p_w'], q)} & {fmt(s['closure'],0)} & "
                   f"{fmt(s['resid'])} & {fmt(s['fr_rec'].mean())} & {SH[best_da]} / {SH[best_fr]} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    tex += [r"\vspace{2mm}", r"\begin{tabular}{@{}l l r c c c c c@{}}", r"\toprule",
            r"regime & proto & $n$ & \multicolumn{5}{c}{recovery $\rho$ of each denoiser (pp; bold = regime best)} \\",
            r"\cmidrule(lr){4-8}",
            r" & & & D & I & S & R & C \\", r"\midrule"]
    for r in REGIMES:
        for proto in ("DA", "frozen"):
            best, order, rec, qmap = rnk[(r, proto)]
            cells = []
            for d in DEN:
                pv = fc.paired_stats(rec[d])
                num = f"{rec[d].mean():+.1f}"
                star = qstar(pv["p_w"], qmap[d]) if d != best else ""
                cells.append(f"\\textbf{{{num}{star}}}" if d == best else f"{num}{star}")
            tex.append(f"{rgname(r, tilde=True)} & {proto} & {st[r]['n']} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    tex += [r"\vspace{2mm}", r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
            r"regime & DA gain & frozen gain & aug gain & \multicolumn{3}{c}{$\Delta_{DA>frozen}$} \\",
            r"\cmidrule(lr){5-7}", r" & & & & mean & $p$ & Holm $q$ \\", r"\midrule"]
    for r in REGIMES:
        g = gains[r]
        pv = fc.paired_stats(g["DA"] - g["frozen"])
        q = qs_p.get(r)
        qstr = f"{q:.3f}" if q is not None else "--"
        if r not in TESTABLE:
            qstr = "desc"
        tex.append(f"{rgname(r, tilde=True)} & {fmt(g['DA'].mean())} & {fmt(g['frozen'].mean())} & "
                   f"{fmt(g['aug'].mean())} & {fmt(pv['d'])} [{fmt(pv['lo'])},{fmt(pv['hi'])}] & "
                   f"{fc.fmt_p(pv['p_w'])} & {qstr} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    wboth(os.path.join(OUT, "table3_effects.md"), "\n".join(md))
    wboth(os.path.join(OUT, "table3_effects.tex"), "\n".join(tex))
    print("wrote table3_effects")


# =============================== TABLE 4 ======================================
def table4():
    md = ["# Table 4 — Recovery by injected SNR (pp vs raw noisy, subject level, 5-den mean)",
          "", "| regime | $n$ | DA @ −5 | DA @ 0 | DA @ +5 | frozen @ −5 | frozen @ 0 | frozen @ +5 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    tex = [r"% Table 4 -- per-SNR recovery", r"\begin{table}[t]", r"\centering", r"\small",
           r"\caption{\textbf{Recovery vs the injected SNR.} pp of balanced accuracy recovered over the raw-noisy "
           r"input (subject level, mean over EEGNet/IFNet and over the five denoisers).}", r"\label{tab:snr}",
           r"\begin{tabular}{@{}ll r r r r r r@{}}", r"\toprule",
           r"regime & $n$ & DA@$-5$ & DA@0 & DA@$+5$ & fr@$-5$ & fr@0 & fr@$+5$ \\", r"\midrule"]
    for r in REGIMES:
        da = [proto_mean_rec(r[0], r[1], "DA", snr).mean() for snr in fc.SNRS]
        fr = [proto_mean_rec(r[0], r[1], "frozen", snr).mean() for snr in fc.SNRS]
        nums = [f"{v:+.1f}" for v in da + fr]
        md.append(f"| {rgname(r)} | {len(fc.regime_splits(*r))} | " + " | ".join(nums) + " |")
        tex.append(rgname(r, tilde=True) + " & " + str(len(fc.regime_splits(*r))) + " & " + " & ".join(nums) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    wboth(os.path.join(OUT, "table4_snr.md"), "\n".join(md))
    wboth(os.path.join(OUT, "table4_snr.tex"), "\n".join(tex))
    print("wrote table4_snr")


# =============================== TABLE 5 (signal domain) =======================
def _conds():
    """(task,paradigm,noise,snr) -> {den: {metric: mean}} over all QUAL rows."""
    out = {}
    for q in fc.QUAL_ROWS:
        k = (q["task"], q["paradigm"], q["noise_type"], q["snr_db"])
        out.setdefault(k, {})[q["denoiser"]] = {m: float(q[f"{m}_mean"])
                                                for m in ("CC", "RRMSE", "SNR_improvement")}
    return out


def table5():
    CONDS = _conds()
    BETTER = {"CC": True, "SNR_improvement": True, "RRMSE": False}
    all_keys = sorted(CONDS)
    # regime weighted means
    wreg = {}
    for r in REGIMES:
        t, p = r
        keys = [k for k in all_keys if (k[0], k[1]) == r]
        wreg[r] = {d: {m: float(np.mean([CONDS[k][d][m] for k in keys if d in CONDS[k]]))
                       for m in BETTER} for d in DEN}
    # ---- md
    md = ["# Table 5 — Signal-domain quality of the denoiser output (vs clean ground truth)",
          "", "Weighted means over the 12 (noise × SNR) conditions per regime. CC and SNR improvement higher is "
              "better; RRMSE lower is better. **Bold** = regime best per metric. "
              "Keys: " + ", ".join(f"{SH[d]}={FULL[d]}" for d in DEN) + ".",
          "", "| regime | CC: " + " ".join(SH[d] for d in DEN) + " | RRMSE: " + " ".join(SH[d] for d in DEN)
              + " | SNR$_{imp}$ (dB): " + " ".join(SH[d] for d in DEN) + " | best (CC/RRMSE/SNR) |",
          "|---|---:|---:|---:|---:|"]
    for r in REGIMES:
        w = wreg[r]
        bests = []
        cols = []
        for m in ("CC", "RRMSE", "SNR_improvement"):
            hi = BETTER[m]
            bd = (max if hi else min)(DEN, key=lambda d: w[d][m])
            bests.append(SH[bd])
            nd = 3 if m != "SNR_improvement" else 2
            cols += ["**" + fmt(w[d][m], nd) + "**" if d == bd else fmt(w[d][m], nd) for d in DEN]
        md.append("| " + " | ".join([rgname(r)] + cols + [" · ".join(bests)]) + " |")
    # ---- pairwise win matrix (48 conditions)
    md += ["", "### Table 5b — Pairwise condition-level win counts (48 = 4 regimes × 4 noise × 3 SNR)",
           "", "Row denoiser beats column denoiser (out of 48) per metric."]
    for m in ("CC", "RRMSE", "SNR_improvement"):
        hi = BETTER[m]
        wins = {a: {b: 0 for b in DEN if b != a} for a in DEN}
        for k in all_keys:
            v = CONDS[k]
            if not set(DEN) <= set(v):
                continue
            for a in DEN:
                for b in DEN:
                    if a != b and ((v[a][m] > v[b][m]) if hi else (v[a][m] < v[b][m])):
                        wins[a][b] += 1
        md.append(f"**{m}** (higher better = {BETTER[m]})")
        md.append("| row\\col | " + " | ".join(f"{FULL[b]}" for b in DEN) + " |")
        md.append("|---|---" + "|---:" * len(DEN) + "|")
        for a in DEN:
            md.append("| " + " | ".join([FULL[a]] + [f"{wins[a][b]}/48" if b != a else "—" for b in DEN]) + " |")
        md.append("")
    # ---- tex
    tex = [r"% Table 5 -- signal domain", r"\begin{table*}[t]", r"\centering", r"\scriptsize",
           r"\caption{\textbf{Signal-domain quality of the denoised output} on the injected-noise trials, evaluated "
           r"against the clean ground truth (CC and SNR improvement higher is better; RRMSE lower is better), weighted "
           r"mean over the 12 (noise, SNR) conditions per regime; bold is the regime best. Lower half (Table 5b in the "
           r"md) gives pairwise condition-level win counts over all 48 conditions. "
           r"D=EEGDnet, I=EEGIFNet, S=SimpleCNN, R=ResCNN, C=CT-DCENet.}", r"\label{tab:signal}",
           r"\begin{tabular}{@{}l c cccccc cccccc cccccc c@{}}", r"\toprule",
           r"regime & & \multicolumn{5}{c}{CC} & \multicolumn{5}{c}{RRMSE} & \multicolumn{5}{c}{SNR$_{imp}$} & best \\",
           r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}\cmidrule(lr){13-17}",
           r" & & D & I & S & R & C & D & I & S & R & C & D & I & S & R & C & \\", r"\midrule"]
    for r in REGIMES:
        w = wreg[r]
        bests = []
        cols = []
        for m in ("CC", "RRMSE", "SNR_improvement"):
            hi = BETTER[m]
            bd = (max if hi else min)(DEN, key=lambda d: w[d][m])
            bests.append(SH[bd])
            nd = 3 if m != "SNR_improvement" else 2
            cols += [f"\\textbf{{{fmt(w[d][m], nd)}}}" if d == bd else fmt(w[d][m], nd) for d in DEN]
        tex.append(" & ".join([rgname(r, tilde=True), ""] + cols + [" ".join(bests)]) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}",
            r"\vspace{2mm}", r"\begin{tabular}{@{}l r@{}}\toprule",
            r"Pairwise wins (row beats column, of 48 conditions) -- CC / RRMSE / SNR$_{imp}$ \\ \midrule"]
    for a in DEN:
        rec = []
        for m in ("CC", "RRMSE", "SNR_improvement"):
            hi = BETTER[m]
            cnt = {b: 0 for b in DEN if b != a}
            for k in all_keys:
                v = CONDS[k]
                if not set(DEN) <= set(v):
                    continue
                for b in DEN:
                    if b != a and ((v[a][m] > v[b][m]) if hi else (v[a][m] < v[b][m])):
                        cnt[b] += 1
            rec.append(" | ".join(f"{cnt[b]}/48" for b in DEN if b != a))
        tex.append(f"{a} & " + " \quad ".join(rec) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    wboth(os.path.join(OUT, "table5_signal.md"), "\n".join(md))
    wboth(os.path.join(OUT, "table5_signal.tex"), "\n".join(tex))
    print("wrote table5_signal")


if __name__ == "__main__":
    wboth(os.path.join(OUT, "table1_setup.md"), T1_MD)
    wboth(os.path.join(OUT, "table1_setup.tex"), T1_TEX)
    print("wrote table1_setup")
    table2()
    table3()
    table4()
    table5()
