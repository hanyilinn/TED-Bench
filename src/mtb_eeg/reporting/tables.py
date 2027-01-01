"""Reporting utilities: Markdown leaderboards and IEEE-style LaTeX tables."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union


def load_summary_csv(path: Union[str, Path]) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _fmt_pct(val: Optional[object], signed: bool = False) -> str:
    if val is None or val == "" or val == "None":
        return "--"
    v = float(val) * 100.0
    return f"{v:+.2f}" if signed else f"{v:.2f}"


def _fmt_sig(q_val: Optional[object]) -> str:
    if q_val is None or q_val == "" or q_val == "None":
        return ""
    q = float(q_val)
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return ""


def render_markdown_leaderboard(
    rows: Sequence[Dict[str, object]], *, synthetic: bool = False
) -> str:
    """Render stratified TED-Bench summary rows into a clean Markdown leaderboard."""
    by_stratum: Dict[tuple, List[Dict[str, object]]] = {}
    for r in rows:
        key = (r["task"], r["dataset"], r["paradigm"], r["decoder"], r["endpoint"], r["protocol"], r["interface"])
        by_stratum.setdefault(key, []).append(r)

    lines = ["# TED-Bench Stratified Evaluation Leaderboard", ""]
    if synthetic:
        lines.extend(["> **Synthetic smoke test.** These scores check the software only. "
                      "They do not represent the paper’s benchmark rankings.", ""])
    for key, srows in sorted(by_stratum.items()):
        task, ds, para, dec, ep, prot, iface = key
        n_u = srows[0].get("n_units", "?")
        clean = _fmt_pct(srows[0].get("clean_score"))
        noisy = _fmt_pct(srows[0].get("noisy_score"))
        lines.append(f"## {task.upper()} / {ds} ({para}) — {dec} [{ep}] | {prot} | {iface} (n={n_u})")
        lines.append(f"Clean baseline: **{clean}%** | Raw noisy: **{noisy}%**")
        lines.append("")
        lines.append("| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|")
        for r in sorted(srows, key=lambda x: float(x["system_score"]), reverse=True):
            q_str = "--"
            if r.get("plugin_gain_q_holm") not in (None, "", "None"):
                q_str = f"{float(r['plugin_gain_q_holm']):.4f}{_fmt_sig(r['plugin_gain_q_holm'])}"
            neg_f = _fmt_pct(r.get("negative_gain_unit_fraction"))
            lines.append(
                f"| {r.get('rank_system_score', '-')} | {r['model']} | {_fmt_pct(r['system_score'])} | "
                f"{_fmt_pct(r.get('plugin_gain'), signed=True)} | "
                f"{_fmt_pct(r.get('clean_preservation_gain'), signed=True)} | {neg_f} | {q_str} |"
            )
        lines.append("")
    return "\n".join(lines)


def render_latex_table(
    rows: Sequence[Dict[str, object]],
    caption: str = "TED-Bench Downstream Denoising Performance",
    label: str = "tab:mtb_eeg_results",
) -> str:
    """Render stratified rows as a compact IEEE booktabs LaTeX table."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{llllrrrr}",
        r"\toprule",
        r"Task / Dataset & Decoder (Protocol) & Model & Clean (\%) & Noisy (\%) & System (\%) & Gain (pp) & Clean Pres. (pp) \\",
        r"\midrule",
    ]
    for r in rows:
        td = f"{str(r['task']).upper()}/{r['dataset']}".replace("_", r"\_")
        dp = f"{r['decoder']} ({r['protocol']})".replace("_", r"\_")
        model = str(r["model"]).replace("_", r"\_")
        sig = _fmt_sig(r.get("plugin_gain_q_holm"))
        lines.append(
            f"{td} & {dp} & {model} & {_fmt_pct(r.get('clean_score'))} & {_fmt_pct(r.get('noisy_score'))} & "
            f"{_fmt_pct(r.get('system_score'))} & {_fmt_pct(r.get('plugin_gain'), signed=True)}{sig} & "
            f"{_fmt_pct(r.get('clean_preservation_gain'), signed=True)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines)
