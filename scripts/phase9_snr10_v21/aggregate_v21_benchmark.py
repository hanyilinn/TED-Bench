"""MTB-EEG v2.1 (10-Point SNR [-7..+2 dB]) Comprehensive Aggregator & Visual Report Generator.

Reads all completed subject/fold shards under `runs/phase9_snr10_v21/` and produces:
  1. Structured CSVs:
     - `v21_summary_all.csv`: Per-(track, task, protocol, model) full metrics with paired 95% CI,
       before/after absolute scores, net gain (Delta pp), clean preservation, composite EOG+EMG,
       waveform CC/RRMSE/Delta-SNR, and latency.
     - `v21_snr10_curves.csv`: Exact 10-point SNR (-7..+2 dB) noisy & denoised curves per model.
     - `v21_per_artifact.csv`: Per-artifact (EOG, EMG, ECG, motion, EOG+EMG) breakdown.
  2. Markdown Big Summary Report (`v21_comprehensive_report.md`):
     - Complete 4-task overview table, per-task leaderboards (Track 1 vs Track 2, P1 vs P2),
       10-SNR progression summary, and before/after impact analysis.
  3. 4 Intuitive Publication-Grade Visualizations (`figures_v21/*.{png,pdf}`):
     - `fig1_snr10_curves_4task`: 4-task 10-SNR (-7..+2 dB) absolute & net-gain curves.
     - `fig2_task_artifact_heatmap`: 18-model x (4 tasks x 4 artifacts + comp + clean) heatmap.
     - `fig3_track1_vs_track2_and_p1_vs_p2`: Zero-Shot vs CleanReg FT shift + P1 vs P2 impact.
     - `fig4_waveform_vs_downstream_pareto`: Waveform CC vs Downstream Gain & Clean-vs-Gain Pareto.
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SNR_10 = (-7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0)
COMP_SNRS = (-5.0, -2.0, 0.0, 2.0)
ARTIFACTS = ("EOG", "EMG", "ECG", "motion")

MODEL_FAMILY: Dict[str, str] = {
    "BandpassNotch": "Classical",
    "WaveletBayes": "Classical",
    "ASR": "Spatial-Classical",
    "SimpleCNN": "1D-CNN",
    "ResCNN": "1D-CNN",
    "EEGDnet": "1D-Transformer",
    "EEGIFNet": "1D-Hybrid",
    "CT_DCENet": "1D-Hybrid",
    "DuoCL": "1D-Hybrid",
    "GCTNet": "1D-Hybrid",
    "EEGDiR": "1D-SSM/RNN",
    "EEGDfus": "1D-Diffusion",
    "STAND_Net": "1D-SNN",
    "BandRouteNet": "1D-BandRouting",
    "DenoFlow_1D": "1D-Flow",
    "Diff_ADN": "1D-DiffGuided",
    "MTGNet": "1D-MambaTF",
    "DenoFlow_MC": "MultiCh-Flow",
}

TASK_META = {
    "mi": {
        "dir": "mi_bci",
        "label": "Motor Imagery — BCIC-IV-2a (N=9)",
        "short": "MI-2a",
        "metric_name": "Balanced Acc (%)",
        "target_units": 9,
    },
    "openbmi": {
        "dir": "openbmi_mi",
        "label": "Motor Imagery — OpenBMI (N=54)",
        "short": "MI-OpenBMI",
        "metric_name": "Balanced Acc (%)",
        "target_units": 54,
    },
    "emotion": {
        "dir": "emotion_deap",
        "label": "Emotion Recognition (DEAP)",
        "short": "Emotion",
        "metric_name": "Macro-F1 (%)",
        "target_units": 20,
    },
    "sleep": {
        "dir": "sleep_sleepedf2mass",
        "label": "Sleep Staging (MASS-SS3)",
        "short": "Sleep",
        "metric_name": "Macro-F1 (%)",
        "target_units": 5,
    },
    "ssvep_deep": {
        "dir": "ssvep_ssvep_bench",
        "label": "SSVEP Deep (Bench-40, In-Band)",
        "short": "SSVEP-Deep",
        "metric_name": "Balanced Acc (%)",
        "target_units": 35,
    },
    "ssvep_all": {
        "dir": "ssvep_ssvep_bench",
        "label": "SSVEP All incl. FBCCA (Bench-40)",
        "short": "SSVEP-All",
        "metric_name": "Balanced Acc (%)",
        "target_units": 35,
    },
}


def bootstrap_ci(vals: Sequence[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return (0.0, 0.0)
    if len(arr) == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def _score_entry(task_key: str, prot: str, score_dict: dict) -> Optional[float]:
    """Extract scalar score (in 0..100 %) for a given task and protocol ('P1' or 'P2')."""
    if not isinstance(score_dict, dict):
        return None
    if task_key in ("mi", "openbmi"):
        prefix = "frozen_clean/" if prot == "P1" else "noise_augmented/"
        vals = [v["balanced_accuracy"] for k, v in score_dict.items() if k.startswith(prefix)]
        return float(np.mean(vals) * 100.0) if vals else None
    if task_key == "sleep":
        prefix = "frozen_clean/" if prot == "P1" else "noise_augmented/"
        vals = [v["macro_f1"] for k, v in score_dict.items() if k.startswith(prefix)]
        return float(np.mean(vals) * 100.0) if vals else None
    if task_key == "emotion":
        prefix = "FC/" if prot == "P1" else "NA/"
        vals = [v["macro_f1"] for k, v in score_dict.items() if k.startswith(prefix)]
        return float(np.mean(vals) * 100.0) if vals else None
    if task_key in ("ssvep_deep", "ssvep_all"):
        prefix = "frozen_clean/" if prot == "P1" else "noise_augmented/"
        vals = []
        for k, v in score_dict.items():
            if not k.startswith(prefix):
                continue
            if task_key == "ssvep_deep" and "FBCCA" in k:
                continue
            vals.append(v["balanced_accuracy"])
        return float(np.mean(vals) * 100.0) if vals else None
    return None


def _extract_unit(task_key: str, data: dict, prot: str) -> Optional[dict]:
    """Extract per-unit clean, clean_pres, per-(art,snr) noisy/denoised, composite, waveform & latency."""
    if task_key in ("mi", "openbmi"):
        p = data.get("paradigms", {}).get("cross_session", {})
        clean_d = p.get("clean", {})
        pres_d = p.get("clean_preservation", {})
        conds = p.get("conditions", {})
        comp = p.get("composite", {})
        lat = p.get("latency_ms_per_trial")
        sig_key = "sig"
    elif task_key == "sleep":
        clean_d = data.get("clean", {})
        pres_d = data.get("clean_preservation", {})
        conds = data.get("conditions", {})
        comp = data.get("composite", {})
        lat = data.get("latency_ms_per_epoch")
        sig_key = "sig"
    elif task_key == "emotion":
        clean_d = data.get("clean", {})
        pres_d = data.get("clean_preservation", {})
        conds = data.get("conditions", {})
        comp = data.get("composite", {})
        lat = data.get("latency_ms_per_trial")
        sig_key = "sig"
    else:
        clean_d = data.get("clean", {})
        pres_d = data.get("clean_preservation", {}).get("metrics", {})
        conds = data.get("inband_8_80", {})
        comp = data.get("composite_inband_8_80", {})
        lat = data.get("latency_ms_per_trial")
        sig_key = "sig_inband"

    c_sc = _score_entry(task_key, prot, clean_d)
    p_sc = _score_entry(task_key, prot, pres_d)
    if c_sc is None or p_sc is None:
        return None

    per_snr_noisy: Dict[float, List[float]] = {s: [] for s in SNR_10}
    per_snr_den: Dict[float, List[float]] = {s: [] for s in SNR_10}
    per_art_gain: Dict[str, List[float]] = {a: [] for a in ARTIFACTS}
    per_art_noisy: Dict[str, List[float]] = {a: [] for a in ARTIFACTS}
    per_art_den: Dict[str, List[float]] = {a: [] for a in ARTIFACTS}
    all_noisy, all_den, all_cc, all_rrmse, all_dsnr = [], [], [], [], []

    for art in ARTIFACTS:
        for snr in SNR_10:
            ck = f"{art}_{snr:.1f}dB"
            e = conds.get(ck)
            if not e:
                continue
            ns = _score_entry(task_key, prot, e.get("noisy", {}))
            dn = _score_entry(task_key, prot, e.get("denoised", {}))
            if ns is None or dn is None:
                continue
            per_snr_noisy[snr].append(ns)
            per_snr_den[snr].append(dn)
            per_art_noisy[art].append(ns)
            per_art_den[art].append(dn)
            per_art_gain[art].append(dn - ns)
            all_noisy.append(ns)
            all_den.append(dn)
            sg = e.get(sig_key)
            if isinstance(sg, dict):
                if "cc" in sg:
                    all_cc.append(float(sg["cc"]))
                if "rrmse" in sg:
                    all_rrmse.append(float(sg["rrmse"]))
                if "delta_snr_db" in sg:
                    all_dsnr.append(float(sg["delta_snr_db"]))

    if not all_noisy:
        return None

    comp_gains, comp_noisy, comp_den = [], [], []
    for snr in COMP_SNRS:
        ck = f"EOG+EMG_{snr:.1f}dB"
        e = comp.get(ck)
        if not e:
            continue
        ns = _score_entry(task_key, prot, e.get("noisy", {}))
        dn = _score_entry(task_key, prot, e.get("denoised", {}))
        if ns is not None and dn is not None:
            comp_noisy.append(ns)
            comp_den.append(dn)
            comp_gains.append(dn - ns)

    return {
        "clean": c_sc,
        "pres": p_sc,
        "clean_delta": p_sc - c_sc,
        "noisy_mean": float(np.mean(all_noisy)),
        "den_mean": float(np.mean(all_den)),
        "gain_mean": float(np.mean(all_den) - np.mean(all_noisy)),
        "comp_noisy": float(np.mean(comp_noisy)) if comp_noisy else np.nan,
        "comp_den": float(np.mean(comp_den)) if comp_den else np.nan,
        "comp_gain": float(np.mean(comp_gains)) if comp_gains else np.nan,
        "by_snr_noisy": {s: float(np.mean(v)) for s, v in per_snr_noisy.items() if v},
        "by_snr_den": {s: float(np.mean(v)) for s, v in per_snr_den.items() if v},
        "by_art_gain": {a: float(np.mean(v)) for a, v in per_art_gain.items() if v},
        "by_art_noisy": {a: float(np.mean(v)) for a, v in per_art_noisy.items() if v},
        "by_art_den": {a: float(np.mean(v)) for a, v in per_art_den.items() if v},
        "cc": float(np.mean(all_cc)) if all_cc else np.nan,
        "rrmse": float(np.mean(all_rrmse)) if all_rrmse else np.nan,
        "delta_snr_db": float(np.mean(all_dsnr)) if all_dsnr else np.nan,
        "lat_ms": float(lat) if lat is not None else np.nan,
    }


def aggregate_all(run_root: Path) -> Tuple[List[dict], List[dict], List[dict]]:
    summary_rows: List[dict] = []
    curve_rows: List[dict] = []
    art_rows: List[dict] = []

    tracks = ("classical_snr10", "track1_zs_snr10", "track2_ft_snr10_cleanreg")
    for track in tracks:
        for task_key, meta in TASK_META.items():
            tdir = run_root / track / meta["dir"]
            if not tdir.is_dir():
                continue
            for model_name in sorted(os.listdir(tdir)):
                mdir = tdir / model_name
                if not mdir.is_dir():
                    continue
                files = sorted(glob.glob(str(mdir / "*.json")))
                if not files:
                    continue
                loaded = []
                for fp in files:
                    try:
                        d = json.loads(Path(fp).read_text(encoding="utf-8"))
                        if d.get("status") == "complete":
                            loaded.append(d)
                    except Exception:
                        continue
                if not loaded:
                    continue

                for prot in ("P1", "P2"):
                    units = [u for u in (_extract_unit(task_key, d, prot) for d in loaded) if u is not None]
                    if not units:
                        continue
                    gains = [u["gain_mean"] for u in units]
                    ci_lo, ci_hi = bootstrap_ci(gains)
                    row = {
                        "track": track,
                        "task": task_key,
                        "protocol": prot,
                        "model": model_name,
                        "family": MODEL_FAMILY.get(model_name, "Other"),
                        "n_units": len(units),
                        "target_units": meta["target_units"],
                        "clean_pct": round(float(np.mean([u["clean"] for u in units])), 2),
                        "noisy_pct": round(float(np.mean([u["noisy_mean"] for u in units])), 2),
                        "denoised_pct": round(float(np.mean([u["den_mean"] for u in units])), 2),
                        "gain_pp": round(float(np.mean(gains)), 2),
                        "ci_lo_pp": round(ci_lo, 2),
                        "ci_hi_pp": round(ci_hi, 2),
                        "clean_pres_pp": round(float(np.mean([u["clean_delta"] for u in units])), 2),
                        "comp_gain_pp": round(float(np.nanmean([u["comp_gain"] for u in units])), 2),
                        "cc": round(float(np.nanmean([u["cc"] for u in units])), 4),
                        "rrmse": round(float(np.nanmean([u["rrmse"] for u in units])), 4),
                        "delta_snr_db": round(float(np.nanmean([u["delta_snr_db"] for u in units])), 2),
                        "lat_ms": round(float(np.nanmean([u["lat_ms"] for u in units])), 2),
                    }
                    summary_rows.append(row)

                    for snr in SNR_10:
                        ns_v = [u["by_snr_noisy"][snr] for u in units if snr in u["by_snr_noisy"]]
                        dn_v = [u["by_snr_den"][snr] for u in units if snr in u["by_snr_den"]]
                        if ns_v and dn_v:
                            curve_rows.append({
                                "track": track,
                                "task": task_key,
                                "protocol": prot,
                                "model": model_name,
                                "family": MODEL_FAMILY.get(model_name, "Other"),
                                "n_units": len(ns_v),
                                "snr_db": snr,
                                "noisy_pct": round(float(np.mean(ns_v)), 2),
                                "denoised_pct": round(float(np.mean(dn_v)), 2),
                                "gain_pp": round(float(np.mean(dn_v) - np.mean(ns_v)), 2),
                            })

                    for art in ARTIFACTS:
                        ag = [u["by_art_gain"][art] for u in units if art in u["by_art_gain"]]
                        an = [u["by_art_noisy"][art] for u in units if art in u["by_art_noisy"]]
                        ad = [u["by_art_den"][art] for u in units if art in u["by_art_den"]]
                        if ag:
                            art_rows.append({
                                "track": track,
                                "task": task_key,
                                "protocol": prot,
                                "model": model_name,
                                "artifact": art,
                                "n_units": len(ag),
                                "noisy_pct": round(float(np.mean(an)), 2),
                                "denoised_pct": round(float(np.mean(ad)), 2),
                                "gain_pp": round(float(np.mean(ag)), 2),
                            })
    return summary_rows, curve_rows, art_rows


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_markdown_report(out_path: Path, summary_rows: List[dict], curve_rows: List[dict], art_rows: List[dict]) -> None:
    lines: List[str] = []
    lines.append("# MTB-EEG v2.1 (10-Point SNR -7..+2 dB) Comprehensive Multi-Task Benchmark Report\n")
    lines.append("- **Contamination Grid**: 10 standard EEGdenoiseNet SNR levels `{-7, -6, -5, -4, -3, -2, -1, 0, +1, +2} dB` (mean `-2.5 dB`) across 4 held-out physiological artifacts (`EOG, EMG, ECG, motion`) + `clean` preservation + blind composite `EOG+EMG` (`-5, -2, 0, +2 dB`).")
    lines.append("- **SSVEP Calibration**: 100% true in-band `[8–80 Hz]` calibrated SNR (eliminating out-of-band EOG dilution).")
    lines.append("- **Dual Tracks**: Track 1 (`track1_zs_snr10`, Zero-Shot EEGdenoiseNet pretrained) vs. Track 2 (`track2_ft_snr10_cleanreg`, Cross-Subject Blind Fine-Tuning aligned to `[-7, +2] dB` + `30–35%` clean + Clean-Identity Regularization).")
    lines.append("- **Dual Protocols**: `P1` (`frozen_clean` decoders) vs. `P2` (`noise_augmented` decoders).\n")

    # 1. Cross-task overall leaderboard (5 datasets: MI-2a, OpenBMI, Emotion, Sleep, SSVEP-Deep)
    core_tasks = ("mi", "openbmi", "emotion", "sleep", "ssvep_deep")
    for track_label, track_keys in [
        ("Track 2 (Cross-Subject CleanReg Fine-Tuned + Classical Baselines) — P1 Frozen-Clean", ("track2_ft_snr10_cleanreg", "classical_snr10")),
        ("Track 1 (Zero-Shot Pretrained + Classical Baselines) — P1 Frozen-Clean", ("track1_zs_snr10", "classical_snr10")),
        ("Track 2 (Cross-Subject CleanReg Fine-Tuned + Classical Baselines) — P2 Noise-Augmented", ("track2_ft_snr10_cleanreg", "classical_snr10")),
    ]:
        prot = "P2" if "P2" in track_label else "P1"
        idx = {(r["model"], r["task"]): r for r in summary_rows if r["track"] in track_keys and r["protocol"] == prot}
        models = sorted({m for m, _ in idx.keys()})
        scored = []
        for m in models:
            vals = [idx[(m, t)]["gain_pp"] for t in core_tasks if (m, t) in idx]
            cleans = [idx[(m, t)]["clean_pres_pp"] for t in core_tasks if (m, t) in idx]
            if not vals:
                continue
            scored.append((float(np.mean(vals)), len(vals), float(np.mean(cleans)), m))
        scored.sort(key=lambda x: (-x[1], -x[0]))

        lines.append(f"\n## {track_label}\n")
        lines.append("| Model | Family | MI-2a Δpp (Noisy→Den) | OpenBMI Δpp (Noisy→Den) | Emotion Δpp (Noisy→Den) | Sleep Δpp (Noisy→Den) | SSVEP-Deep Δpp (Noisy→Den) | Mean5 Δpp | Mean5 Clean Δpp |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for mean_g, n_t, mean_c, m in scored:
            cells = []
            for t in core_tasks:
                r = idx.get((m, t))
                if r is None:
                    cells.append("—")
                else:
                    tag_n = f"*" if r["n_units"] < r["target_units"] else ""
                    cells.append(f"**{r['gain_pp']:+.2f}**{tag_n} ({r['noisy_pct']:.1f}→{r['denoised_pct']:.1f})")
            lines.append(
                f"| `{m}` | {MODEL_FAMILY.get(m, 'Other')} | {' | '.join(cells)} | **{mean_g:+.2f}** ({n_t}/5) | {mean_c:+.2f} |"
            )

    # 2. Detailed per-task tables (P1)
    for task_key in ("mi", "openbmi", "emotion", "sleep", "ssvep_deep", "ssvep_all"):
        meta = TASK_META[task_key]
        lines.append(f"\n## Detailed Task Breakdown: {meta['label']} [P1 Frozen-Clean]\n")
        for track in ("track2_ft_snr10_cleanreg", "track1_zs_snr10", "classical_snr10"):
            rows = [r for r in summary_rows if r["task"] == task_key and r["track"] == track and r["protocol"] == "P1"]
            if not rows:
                continue
            rows.sort(key=lambda r: -r["gain_pp"])
            lines.append(f"\n### `{track}`\n")
            lines.append("| Model | n | Clean (%) | Noisy (%) | Denoised (%) | Gain Δpp (95% CI) | Clean Δpp | Comp Δpp | CC | RRMSE | ΔSNR (dB) | Lat (ms) |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for r in rows:
                lines.append(
                    f"| `{r['model']}` | {r['n_units']}/{r['target_units']} | {r['clean_pct']:.2f} | {r['noisy_pct']:.2f} | "
                    f"{r['denoised_pct']:.2f} | **{r['gain_pp']:+.2f}** [{r['ci_lo_pp']:+.2f}, {r['ci_hi_pp']:+.2f}] | "
                    f"{r['clean_pres_pp']:+.2f} | {r['comp_gain_pp']:+.2f} | {r['cc']:.3f} | {r['rrmse']:.3f} | {r['delta_snr_db']:+.2f} | {r['lat_ms']:.1f} |"
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_figures(fig_dir: Path, summary_rows: List[dict], curve_rows: List[dict], art_rows: List[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
    })

    # ------------------------------------------------------------------
    # Figure 1: 5-Dataset x 10-Point SNR (-7..+2 dB) Before vs After Curves
    #           + Panel 6: 5-Dataset Mean Net Gain vs Input SNR
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6), sharex=True)
    rep_models = [
        ("DenoFlow_MC", "#111111", "-o", "DenoFlow-MC (Multi-Ch)"),
        ("Diff_ADN", "#d62728", "-s", "Diff-ADN (1D DiffGuided)"),
        ("DenoFlow_1D", "#1f77b4", "-^", "DenoFlow-1D (1D Flow)"),
        ("MTGNet", "#9467bd", "-D", "MTGNet (1D MambaTF)"),
        ("STAND_Net", "#ff7f0e", "-v", "STAND-Net (1D SNN)"),
        ("ResCNN", "#2ca02c", "--P", "ResCNN (1D CNN)"),
        ("EEGDnet", "#17becf", "--X", "EEGDnet (1D Transf.)"),
        ("EEGDfus", "#8c564b", ":*", "EEGDfus (1D DDPM)"),
    ]
    core_tasks = ("mi", "openbmi", "emotion", "sleep", "ssvep_deep")
    for ax, tk in zip(axes.flat[:5], core_tasks):
        meta = TASK_META[tk]
        sub_c = [r for r in curve_rows if r["task"] == tk and r["protocol"] == "P1" and r["track"] == "track2_ft_snr10_cleanreg"]
        if not sub_c:
            sub_c = [r for r in curve_rows if r["task"] == tk and r["protocol"] == "P1"]
        if not sub_c:
            ax.set_title(f"{meta['label']} (pending)")
            continue
        noisy_by_snr = defaultdict(list)
        for r in sub_c:
            noisy_by_snr[r["snr_db"]].append(r["noisy_pct"])
        xs_n = sorted(noisy_by_snr.keys())
        ys_n = [np.mean(noisy_by_snr[s]) for s in xs_n]
        ax.plot(xs_n, ys_n, color="#666666", linestyle="--", linewidth=2.2, label="Noisy (No Denoising)", zorder=2)

        clean_vals = [r["clean_pct"] for r in summary_rows if r["task"] == tk and r["protocol"] == "P1"]
        if clean_vals:
            c_ref = float(np.median(clean_vals))
            ax.axhline(c_ref, color="#333333", linestyle=":", linewidth=1.3, alpha=0.8, label=f"Clean Ceiling ({c_ref:.1f}%)")

        for m, col, fmt, lbl in rep_models:
            pts = sorted([r for r in sub_c if r["model"] == m], key=lambda x: x["snr_db"])
            if not pts:
                continue
            ax.plot([p["snr_db"] for p in pts], [p["denoised_pct"] for p in pts], fmt, color=col, linewidth=1.8, markersize=4.5, label=lbl)

        ax.set_title(meta["label"], fontweight="bold")
        ax.set_ylabel(meta["metric_name"])
        ax.set_xticks(list(SNR_10))
        ax.grid(True, alpha=0.3)

    # Panel 6: 5-Dataset Mean Net Gain (Delta pp) across -7..+2 dB
    ax_mean = axes.flat[5]
    ax_mean.axhline(0.0, color="#666666", linestyle="--", linewidth=1.8, zorder=1)
    for m, col, fmt, lbl in rep_models:
        snr_gains = defaultdict(list)
        for tk in core_tasks:
            for r in curve_rows:
                if r["task"] == tk and r["protocol"] == "P1" and r["track"] == "track2_ft_snr10_cleanreg" and r["model"] == m:
                    snr_gains[r["snr_db"]].append(r["gain_pp"])
        xs_m = sorted(snr_gains.keys())
        if xs_m:
            ys_m = [float(np.mean(snr_gains[s])) for s in xs_m]
            ax_mean.plot(xs_m, ys_m, fmt, color=col, linewidth=1.9, markersize=4.5, label=lbl)
    ax_mean.set_title("5-Dataset Mean Net Gain (Δpp vs. Noisy)", fontweight="bold")
    ax_mean.set_ylabel("Mean Net Gain (Δpp)")
    ax_mean.set_xticks(list(SNR_10))
    ax_mean.grid(True, alpha=0.3)

    for c_idx in range(3):
        axes[1, c_idx].set_xlabel("Input SNR (dB) — EEGdenoiseNet 10-Point Grid")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if not handles:
        for a in axes.flat:
            handles, labels = a.get_legend_handles_labels()
            if handles:
                break
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5, frameon=True)
    fig.suptitle("MTB-EEG v2.1 (5 Datasets): Downstream Decoding Recovery Across 10 SNR Levels (-7 to +2 dB, Track 2 P1)", y=1.02, fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig1_snr10_curves_4task.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: 18-Model x (5 Datasets x 4 Artifacts + Clean) Gain Heatmap
    # ------------------------------------------------------------------
    art_idx = {(r["model"], r["task"], r["artifact"]): r["gain_pp"]
               for r in art_rows if r["protocol"] == "P1" and r["track"] in ("track2_ft_snr10_cleanreg", "classical_snr10")}
    sum_idx = {(r["model"], r["task"]): r
               for r in summary_rows if r["protocol"] == "P1" and r["track"] in ("track2_ft_snr10_cleanreg", "classical_snr10")}
    all_models = sorted({m for m, _ in sum_idx.keys()},
                        key=lambda m: -np.nanmean([sum_idx[(m, t)]["gain_pp"] for t in core_tasks if (m, t) in sum_idx]))
    cols = []
    col_labels = []
    for tk in core_tasks:
        sh = TASK_META[tk]["short"]
        for art in ARTIFACTS:
            cols.append((tk, art))
            col_labels.append(f"{sh}\n{art}")
        cols.append((tk, "CLEAN"))
        col_labels.append(f"{sh}\nClean")

    if all_models:
        mat = np.full((len(all_models), len(cols)), np.nan)
        for i, m in enumerate(all_models):
            for j, (tk, colk) in enumerate(cols):
                if colk == "CLEAN":
                    if (m, tk) in sum_idx:
                        mat[i, j] = sum_idx[(m, tk)]["clean_pres_pp"]
                else:
                    if (m, tk, colk) in art_idx:
                        mat[i, j] = art_idx[(m, tk, colk)]

        fig, ax = plt.subplots(figsize=(20.5, max(7.0, 0.50 * len(all_models))))
        vmax = 20.0
        im = ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(col_labels, fontsize=8.0)
        ax.set_yticks(range(len(all_models)))
        ax.set_yticklabels([f"{m} ({MODEL_FAMILY.get(m, '')})" for m in all_models], fontsize=9)
        for i in range(len(all_models)):
            for j in range(len(cols)):
                v = mat[i, j]
                if np.isfinite(v):
                    txt_col = "white" if abs(v) > 11.0 else "black"
                    ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7.2, color=txt_col)
        for sep in (4.5, 9.5, 14.5, 19.5):
            ax.axvline(sep, color="black", linewidth=1.6)
        cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01)
        cbar.set_label("Downstream Δpp vs. Noisy (or ΔClean)", fontsize=9.5)
        ax.set_title("MTB-EEG v2.1 (5 Datasets): Per-Dataset × Per-Artifact Net Gain & Clean Preservation Matrix (Track 2 P1, -7..+2 dB)", fontweight="bold", pad=12)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(fig_dir / f"fig2_task_artifact_heatmap.{ext}", bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Track 1 (Zero-Shot) vs Track 2 (CleanReg FT) & P1 vs P2
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 5, figsize=(19.5, 5.8), sharey=True)
    t1_idx = {(r["model"], r["task"]): r["gain_pp"] for r in summary_rows if r["track"] == "track1_zs_snr10" and r["protocol"] == "P1"}
    t2_p1 = {(r["model"], r["task"]): r["gain_pp"] for r in summary_rows if r["track"] == "track2_ft_snr10_cleanreg" and r["protocol"] == "P1"}
    t2_p2 = {(r["model"], r["task"]): r["gain_pp"] for r in summary_rows if r["track"] == "track2_ft_snr10_cleanreg" and r["protocol"] == "P2"}
    neural14 = [m for m in all_models if MODEL_FAMILY.get(m, "").startswith("1D-") or m == "DenoFlow_MC"]
    y_pos = np.arange(len(neural14))
    for ax, tk in zip(axes, core_tasks):
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        for idx_m, m in enumerate(neural14):
            v1 = t1_idx.get((m, tk))
            v2 = t2_p1.get((m, tk))
            v2p = t2_p2.get((m, tk))
            if v1 is not None and v2 is not None:
                ax.plot([v1, v2], [idx_m, idx_m], color="#888888", linewidth=1.4, zorder=1)
            if v1 is not None:
                ax.scatter(v1, idx_m, color="#d62728", s=45, zorder=3, label="Track 1 Zero-Shot (P1)" if (idx_m == 0 and tk == core_tasks[0]) else "")
            if v2 is not None:
                ax.scatter(v2, idx_m, color="#1f77b4", s=55, zorder=4, label="Track 2 CleanReg FT (P1)" if (idx_m == 0 and tk == core_tasks[0]) else "")
            if v2p is not None:
                ax.scatter(v2p, idx_m, color="#2ca02c", marker="^", s=42, zorder=5, label="Track 2 CleanReg FT (P2 Noise-Aug)" if (idx_m == 0 and tk == core_tasks[0]) else "")
        ax.set_title(TASK_META[tk]["short"], fontweight="bold")
        ax.set_xlabel("Net Downstream Gain (Δpp)")
        ax.grid(True, axis="x", alpha=0.3)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(neural14, fontsize=9)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True)
    fig.suptitle("Impact of Domain-Aligned Fine-Tuning (Track 1 → Track 2) and Decoder Robustness (P1 vs. P2) Across 5 Datasets", y=1.07, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig3_track1_vs_track2_and_p1_vs_p2.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Waveform CC vs Downstream Gain & Clean-Preservation Pareto
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    task_colors = {
        "mi": "#1f77b4",
        "openbmi": "#17becf",
        "emotion": "#ff7f0e",
        "sleep": "#2ca02c",
        "ssvep_deep": "#d62728",
    }
    try:
        from scipy.stats import spearmanr
    except Exception:
        spearmanr = None
    for tk in core_tasks:
        pts = [r for r in summary_rows if r["task"] == tk and r["protocol"] == "P1" and r["track"] == "track2_ft_snr10_cleanreg"]
        xs = [r["cc"] for r in pts if np.isfinite(r["cc"])]
        ys = [r["gain_pp"] for r in pts if np.isfinite(r["cc"])]
        if xs:
            lbl = TASK_META[tk]["short"]
            if spearmanr is not None and len(xs) >= 5:
                rho, pval = spearmanr(xs, ys)
                lbl = f"{lbl} (ρ={rho:+.2f})"
            ax1.scatter(xs, ys, color=task_colors[tk], s=55, alpha=0.85, label=lbl)
            for r in pts:
                if np.isfinite(r["cc"]) and r["model"] in ("Diff_ADN", "DenoFlow_1D", "MTGNet", "EEGDfus", "DenoFlow_MC"):
                    ax1.annotate(r["model"], (r["cc"], r["gain_pp"]), fontsize=7, alpha=0.85, xytext=(3, 2), textcoords="offset points")
    ax1.axhline(0, color="black", linestyle="--", linewidth=0.9)
    ax1.set_xlabel("Waveform Correlation Coefficient (CC)")
    ax1.set_ylabel("Downstream Net Gain (Δpp, P1)")
    ax1.set_title("Signal Quality (CC) vs. Downstream Utility (5 Datasets)", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5, loc="lower right")

    # Right panel: 5-dataset mean Clean Preservation vs 5-dataset mean Gain (Track 2 + Classical)
    for m in all_models:
        gs = [sum_idx[(m, t)]["gain_pp"] for t in core_tasks if (m, t) in sum_idx]
        cs = [sum_idx[(m, t)]["clean_pres_pp"] for t in core_tasks if (m, t) in sum_idx]
        ls = [sum_idx[(m, t)]["lat_ms"] for t in core_tasks if (m, t) in sum_idx and np.isfinite(sum_idx[(m, t)]["lat_ms"])]
        if not gs:
            continue
        gx, cy = float(np.mean(cs)), float(np.mean(gs))
        sz = max(35.0, min(350.0, 25.0 * np.log1p(float(np.mean(ls)) if ls else 10.0)))
        col = "#111111" if m == "DenoFlow_MC" else ("#2ca02c" if MODEL_FAMILY.get(m, "").startswith("Classical") or "Spatial" in MODEL_FAMILY.get(m, "") else "#1f77b4")
        ax2.scatter(gx, cy, s=sz, color=col, alpha=0.82, edgecolors="white", linewidth=0.8)
        dy = 4 if m not in ("BandRouteNet", "EEGDiR", "SimpleCNN") else -9
        ax2.annotate(m, (gx, cy), fontsize=8, xytext=(5, dy), textcoords="offset points")
    ax2.axhline(0, color="black", linestyle="--", linewidth=0.9)
    ax2.axvline(0, color="black", linestyle=":", linewidth=0.9)
    ax2.set_xlabel("5-Dataset Mean Clean Preservation ΔClean (pp) — Closer to 0 is Better")
    ax2.set_ylabel("5-Dataset Mean Downstream Gain Δpp (P1)")
    ax2.set_title("Clean Fidelity vs. Downstream Gain Pareto (Bubble ~ log Latency)", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig4_waveform_vs_downstream_pareto.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", type=Path, default=paths().output_root / "phase9_snr10_v21")
    ap.add_argument("--out-dir", type=Path, default=package_root() / "leaderboard/v21_snr10")
    args = ap.parse_args()

    summary_rows, curve_rows, art_rows = aggregate_all(args.run_root)
    _write_csv(args.out_dir / "v21_summary_all.csv", summary_rows)
    _write_csv(args.out_dir / "v21_snr10_curves.csv", curve_rows)
    _write_csv(args.out_dir / "v21_per_artifact.csv", art_rows)
    write_markdown_report(args.out_dir / "v21_comprehensive_report.md", summary_rows, curve_rows, art_rows)
    generate_figures(args.out_dir / "figures_v21", summary_rows, curve_rows, art_rows)
    print(f"[v21 Aggregate DONE] summary={len(summary_rows)} curves={len(curve_rows)} art={len(art_rows)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
