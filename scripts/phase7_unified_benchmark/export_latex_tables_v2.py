"""Export publication-grade IEEE Transactions booktabs LaTeX tables directly from Phase 7/7b CSVs.

Generates `leaderboard/latex_tables_v2.tex` containing:
  - Table A: Unified 4-Task Dual-Track Main Benchmark Leaderboard (Track 1 Zero-Shot vs Track 2 Cross-Subject Fine-Tuned)
             for all 14 Neural 1D + DenoFlow_MC + 3 Classical/Spatial methods (= 18 published methods).
  - Table B: Preprocessing & Interface Ablation Ladder (Raw ZS -> +Task Passband -> +Per-Ch MSE FT vs Trial-RMS+ComplexSpec).
  - Table C: Per-Decoder SSVEP Breakdown (FBCCA vs CNNFormer vs SSVEPformer) under Track 1 & Track 2.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


MODEL_DISPLAY: Dict[str, str] = {
    "BandpassNotch": r"\texttt{BandpassNotch}",
    "WaveletBayes": r"\texttt{WaveletBayes}",
    "ASR": r"\texttt{ASR}",
    "SimpleCNN": r"\texttt{SimpleCNN}",
    "ResCNN": r"\texttt{ResCNN}",
    "EEGDnet": r"\texttt{EEGDnet}",
    "EEGIFNet": r"\texttt{EEGIFNet}",
    "CT_DCENet": r"\texttt{CT-DCENet}",
    "DuoCL": r"\texttt{DuoCL}",
    "GCTNet": r"\texttt{GCTNet}",
    "EEGDiR": r"\texttt{EEGDiR}",
    "EEGDfus": r"\texttt{EEGDfus}",
    "STAND_Net": r"\texttt{STAND-Net}",
    "BandRouteNet": r"\texttt{BandRouteNet}",
    "DenoFlow_1D": r"\texttt{DenoFlow-1D}",
    "Diff_ADN": r"\texttt{Diff-ADN}",
    "MTGNet": r"\texttt{MTGNet}",
    "DenoFlow_MC": r"\texttt{DenoFlow-MC}$^\ddagger$",
}

ORDERED_MODELS: Tuple[str, ...] = (
    # Classical / Spatial
    "BandpassNotch",
    "WaveletBayes",
    "ASR",
    # 1D Neural (chronological / family order)
    "SimpleCNN",
    "ResCNN",
    "EEGDnet",
    "EEGIFNet",
    "CT_DCENet",
    "DuoCL",
    "GCTNet",
    "EEGDiR",
    "EEGDfus",
    "STAND_Net",
    "BandRouteNet",
    "DenoFlow_1D",
    "Diff_ADN",
    "MTGNet",
    # Multi-channel spatial reference
    "DenoFlow_MC",
)

MODEL_YEAR: Dict[str, str] = {
    "BandpassNotch": "Classical",
    "WaveletBayes": "Classical",
    "ASR": "Spatial",
    "SimpleCNN": "1D-CNN (2021)",
    "ResCNN": "1D-CNN (2021)",
    "EEGDnet": "1D-Transf. (2022)",
    "EEGIFNet": "1D-Hybrid (2023)",
    "CT_DCENet": "1D-Hybrid (2024)",
    "DuoCL": "1D-Hybrid (2024)",
    "GCTNet": "1D-Hybrid (2023)",
    "EEGDiR": "1D-SSM/RNN (2024)",
    "EEGDfus": "1D-Diff. (2025)",
    "STAND_Net": "1D-SNN (2026)",
    "BandRouteNet": "1D-BandRt. (2026)",
    "DenoFlow_1D": "1D-Flow (2026)",
    "Diff_ADN": "1D-DiffRef. (2026)",
    "MTGNet": "2D-STFT Mamba (2026)",
    "DenoFlow_MC": "MC-Flow (2026)",
}


def _fmt_pp(val: Optional[float], bold: bool = False) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "---"
    s = f"{val:+.2f}"
    return rf"\textbf{{{s}}}" if bold else s


def _fmt_lat(val: Optional[float]) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "---"
    return f"{val:.1f}" if val < 100 else f"{val:.0f}"


def _lookup(df: pd.DataFrame, run_tag: str, subtask: str, model: str, protocol: str = "frozen_clean") -> Optional[pd.Series]:
    sub = df[(df["run_tag"] == run_tag) & (df["subtask"] == subtask) & (df["model"] == model) & (df["protocol"] == protocol)]
    if sub.empty:
        return None
    return sub.iloc[0]


def generate_main_dual_track_table(df: pd.DataFrame) -> str:
    tasks = [
        ("mi_bci/cross_session", "MI (BCIC-2a)"),
        ("DEAP", "Emotion (DEAP)"),
        ("sleep_sleepedf2mass", "Sleep (MASS)"),
        ("ssvep_ssvep_bench/inband_8_80_deep", "SSVEP (Deep)"),
    ]
    best_t1: Dict[str, float] = {}
    best_t2: Dict[str, float] = {}
    for tk, _ in tasks:
        s1 = df[(df["run_tag"] == "track1_zs_aligned") & (df["subtask"] == tk) & (df["protocol"] == "frozen_clean")]
        s2 = df[(df["run_tag"] == "track2_ft_aligned") & (df["subtask"] == tk) & (df["protocol"] == "frozen_clean")]
        best_t1[tk] = float(s1["gain_pp"].max()) if not s1.empty else np.nan
        best_t2[tk] = float(s2["gain_pp"].max()) if not s2.empty else np.nan

    lines: List[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{MTB-EEG Unified Dual-Track 4-Task Benchmark Main Leaderboard (P1 Frozen-Clean Decoders, Core-3-SNR $\{-5, 0, +5\}\dB$, $\Delta$ Primary Metric in pp). Track 1 evaluates zero-shot EEGdenoiseNet checkpoints under task-aligned passbands; Track 2 evaluates unified cross-subject/cross-dataset blind task-domain fine-tuning (\texttt{per\_channel}, native loss). Bold marks column best.}",
        r"\label{tab:main_dual_track}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccccccc}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{\textbf{Track 1: Zero-Shot (Task-Aligned Passband)}} & \multicolumn{4}{c}{\textbf{Track 2: Unified Cross-Subject Fine-Tuned}} & \multicolumn{3}{c}{\textbf{Track 2 Auxiliary (4-Task Avg)}} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-13}",
        r"\textbf{Model} & \textbf{Family (Year)} & \textbf{MI} & \textbf{DEAP} & \textbf{Sleep} & \textbf{SSVEP}$^\dagger$ & \textbf{MI} & \textbf{DEAP} & \textbf{Sleep} & \textbf{SSVEP}$^\dagger$ & \textbf{Mean $\Delta$} & \textbf{Clean $\Delta$} & \textbf{Comp $\Delta$} \\",
        r"\midrule",
    ]

    for idx, m in enumerate(ORDERED_MODELS):
        if m == "SimpleCNN":
            lines.append(r"\midrule")
        elif m == "DenoFlow_MC":
            lines.append(r"\midrule")

        present_any = any(
            _lookup(df, rt, tk, m) is not None
            for rt in ("track1_zs_aligned", "track2_ft_aligned")
            for tk, _ in tasks
        )
        if not present_any:
            continue

        row_cells = [MODEL_DISPLAY.get(m, m), MODEL_YEAR.get(m, "")]
        # Track 1
        for tk, _ in tasks:
            r = _lookup(df, "track1_zs_aligned", tk, m)
            v = float(r["gain_pp"]) if r is not None else np.nan
            is_best = (not np.isnan(v)) and (not np.isnan(best_t1[tk])) and (abs(v - best_t1[tk]) < 1e-6)
            row_cells.append(_fmt_pp(v, bold=is_best))
        # Track 2
        t2_gains, t2_cleans, t2_comps = [], [], []
        for tk, _ in tasks:
            r = _lookup(df, "track2_ft_aligned", tk, m)
            v = float(r["gain_pp"]) if r is not None else np.nan
            is_best = (not np.isnan(v)) and (not np.isnan(best_t2[tk])) and (abs(v - best_t2[tk]) < 1e-6)
            row_cells.append(_fmt_pp(v, bold=is_best))
            if r is not None:
                t2_gains.append(float(r["gain_pp"]))
                if pd.notna(r["clean_pres_pp"]):
                    t2_cleans.append(float(r["clean_pres_pp"]))
                if pd.notna(r["comp_gain_pp"]):
                    t2_comps.append(float(r["comp_gain_pp"]))

        if len(t2_gains) == 4:
            row_cells.append(_fmt_pp(float(np.mean(t2_gains))))
            row_cells.append(_fmt_pp(float(np.mean(t2_cleans)) if t2_cleans else np.nan))
            row_cells.append(_fmt_pp(float(np.mean(t2_comps)) if t2_comps else np.nan))
        else:
            row_cells.extend(["---", "---", "---"])

        lines.append(" & ".join(row_cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\multicolumn{13}{l}{\footnotesize $^\dagger$SSVEP In-Band $[8\text{--}80\,\text{Hz}]$ deep decoders (\texttt{CNNFormer}, \texttt{SSVEPformer}; $N=35$). $^\ddagger$Multi-channel spatial rectified-flow reference (takes all $C$ electrodes jointly).}",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def generate_ablation_table(df: pd.DataFrame) -> str:
    ab5 = ("ResCNN", "EEGDnet", "EEGIFNet", "CT_DCENet", "GCTNet")
    stages = [
        ("ablation_zs_raw", "Raw ZS (No PB)"),
        ("track1_zs_aligned", "+Task Passband"),
        ("ablation_ft_mse_pc", "+Cross-Subj FT (PC+MSE)"),
        ("ablation_ft_spec_trms", "Alt: Trial-RMS+Spec"),
    ]
    tasks = [
        ("mi_bci/cross_session", "MI"),
        ("sleep_sleepedf2mass", "Sleep"),
        ("ssvep_ssvep_bench/inband_8_80_deep", "SSVEP-Deep"),
    ]
    lines: List[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Controlled Preprocessing \& Fine-Tuning Interface Ablation on 5 Classic 1D Architectures (P1 Frozen-Clean, Core-3-SNR $\Delta$ in pp). Aligning task passbands and applying per-channel native-loss cross-subject fine-tuning (\texttt{PC+MSE}) flips Sleep and SSVEP gains positive, whereas directly transplanting multi-channel \texttt{Trial-RMS+ComplexSpec} destabilizes 1D models on SSVEP.}",
        r"\label{tab:ablation_ladder}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccccc}",
        r"\toprule",
        r" & \multicolumn{4}{c}{\textbf{MI (BCIC-IV-2a, $N=9$)}} & \multicolumn{4}{c}{\textbf{Sleep (MASS-SS3, $N=5$)}} & \multicolumn{4}{c}{\textbf{SSVEP Deep (Bench-40, $N=35$)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
        r"\textbf{Model} & \textbf{Raw ZS} & \textbf{+Passband} & \textbf{+FT (PC)} & \textbf{FT (tRMS)} & \textbf{Raw ZS} & \textbf{+Passband} & \textbf{+FT (PC)} & \textbf{FT (tRMS)} & \textbf{Raw ZS} & \textbf{+Passband} & \textbf{+FT (PC)} & \textbf{FT (tRMS)} \\",
        r"\midrule",
    ]
    for m in ab5:
        cells = [MODEL_DISPLAY.get(m, m)]
        for tk, _ in tasks:
            vals = []
            for rt, _ in stages:
                r = _lookup(df, rt, tk, m)
                vals.append(float(r["gain_pp"]) if r is not None else np.nan)
            best_v = np.nanmax(vals) if any(not np.isnan(x) for x in vals) else np.nan
            for v in vals:
                is_b = (not np.isnan(v)) and (not np.isnan(best_v)) and (abs(v - best_v) < 1e-6)
                cells.append(_fmt_pp(v, bold=is_b))
        lines.append(" & ".join(cells) + r" \\")
    # Mean row
    lines.append(r"\midrule")
    mean_cells = [r"\textbf{5-Model Mean}"]
    for tk, _ in tasks:
        for rt, _ in stages:
            vs = [
                float(_lookup(df, rt, tk, m)["gain_pp"])
                for m in ab5
                if _lookup(df, rt, tk, m) is not None
            ]
            mean_cells.append(_fmt_pp(float(np.mean(vs)) if len(vs) == len(ab5) else np.nan, bold=(rt == "ablation_ft_mse_pc")))
    lines.append(" & ".join(mean_cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def generate_ssvep_per_decoder_table(df_dec: pd.DataFrame) -> str:
    decs = ["fbcca", "cnnformer", "ssvepformer"]
    lines: List[str] = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Per-Decoder SSVEP Breakdown (Benchmark-40 In-Band $[8\text{--}80\,\text{Hz}]$, $N=35$, P1 $\Delta$ Balanced Accuracy in pp). Single-channel fine-tuning yields positive gains on learned deep decoders (\texttt{CNNFormer}, \texttt{SSVEPformer}) yet still degrades analytic whitening (\texttt{FBCCA}), isolating the structural spatial ceiling broken by multi-channel \texttt{DenoFlow-MC}.}",
        r"\label{tab:ssvep_per_decoder}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{\textbf{Track 1 (Zero-Shot)}} & \multicolumn{3}{c}{\textbf{Track 2 (Fine-Tuned)}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"\textbf{Model} & \textbf{FBCCA} & \textbf{CNNF.} & \textbf{SSVEPf.} & \textbf{FBCCA} & \textbf{CNNF.} & \textbf{SSVEPf.} \\",
        r"\midrule",
    ]
    sub = df_dec[(df_dec["subtask"] == "ssvep_ssvep_bench/inband_8_80") & (df_dec["protocol"] == "frozen_clean")]
    # Case-insensitive decoder matching
    sub = sub.copy()
    sub["_dec_low"] = sub["decoder"].astype(str).str.lower()
    for m in ORDERED_MODELS:
        sm = sub[sub["model"] == m]
        if sm.empty:
            continue
        cells = [MODEL_DISPLAY.get(m, m)]
        for rt in ("track1_zs_aligned", "track2_ft_aligned"):
            for d in decs:
                row = sm[(sm["run_tag"] == rt) & (sm["_dec_low"] == d)]
                cells.append(_fmt_pp(float(row["gain_pp"].iloc[0])) if not row.empty else "---")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all-csv", type=Path, default=Path("leaderboard/unified_benchmark_v2_all.csv"))
    ap.add_argument("--dec-csv", type=Path, default=Path("leaderboard/unified_benchmark_v2_per_decoder.csv"))
    ap.add_argument("--out-tex", type=Path, default=Path("leaderboard/latex_tables_v2.tex"))
    args = ap.parse_args()

    df_all = pd.read_csv(args.all_csv)
    df_dec = pd.read_csv(args.dec_csv) if args.dec_csv.is_file() else pd.DataFrame()

    blocks = [
        "% Auto-generated by scripts/phase7_unified_benchmark/export_latex_tables_v2.py",
        "% Do not edit by hand; regenerate directly from leaderboard/unified_benchmark_v2_*.csv\n",
        generate_main_dual_track_table(df_all),
        "\n",
        generate_ablation_table(df_all),
    ]
    if not df_dec.empty:
        blocks.extend(["\n", generate_ssvep_per_decoder_table(df_dec)])

    args.out_tex.parent.mkdir(parents=True, exist_ok=True)
    args.out_tex.write_text("\n".join(blocks) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_tex} ({len(blocks)} sections)")


if __name__ == "__main__":
    main()
