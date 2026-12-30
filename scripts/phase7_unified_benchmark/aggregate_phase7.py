"""Aggregate Phase 7 Unified 4-Task Benchmark results into aligned CSVs, per-decoder tables,
paired bootstrap/Wilcoxon statistics, LaTeX tables, and markdown summary.

Reads atomic JSON shards from runs/phase7_unified/<run_tag>/<task_dir>/<model>/*.json,
plus (for Track 2 multi-channel reference) leaderboard/phase5_bandroutenet_vs_denoflow_v1.csv.

Produces:
  - leaderboard/unified_benchmark_v2_all.csv          (Task-mean summary: all models x tasks x tracks x protocols)
  - leaderboard/unified_benchmark_v2_per_decoder.csv  (Per-decoder breakdown, e.g. CNNFormer/SSVEPformer/FBCCA)
  - leaderboard/unified_benchmark_v2_summary.md       (Human-readable complete summary)
  - leaderboard/latex_tables_v2.tex                   (Ready-to-include IEEE Transactions LaTeX tables)
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
CORE_SNRS = ("-5.0dB", "0.0dB", "5.0dB")

MODEL_FAMILY = {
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


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 5000, seed: int = 2026) -> Tuple[float, float]:
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return float(vals[0]), float(vals[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    qvals = [float("nan")] * m
    valid = [(i, p) for i, p in enumerate(pvals) if np.isfinite(p)]
    if not valid:
        return qvals
    valid.sort(key=lambda t: t[1])
    k = len(valid)
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(valid):
        adj = min(1.0, p * (k - rank))
        running_max = max(running_max, adj)
        qvals[orig_i] = round(running_max, 6)
    return qvals


def _extract_mi_unit(
    d: dict, paradigm: str = "cross_session", protocol: str = "frozen_clean", decoder: Optional[str] = None
) -> Optional[dict]:
    p = d.get("paradigms", {}).get(paradigm)
    if not p:
        return None

    def _score(block: dict) -> float:
        if decoder is not None:
            for k, v in block.items():
                if k.startswith(protocol + "/") and k.endswith("/" + decoder):
                    return float(v["balanced_accuracy"])
            return float("nan")
        vals = [v["balanced_accuracy"] for k, v in block.items() if k.startswith(protocol + "/")]
        return float(np.mean(vals)) if vals else float("nan")

    clean = _score(p["clean"])
    if not np.isfinite(clean):
        return None
    cp = _score(p["clean_preservation"])
    n_vals, d_vals, cc_vals, ds_vals, fs_vals, cnl_vals = [], [], [], [], [], []
    per_art: Dict[str, List[float]] = {a: [] for a in ARTIFACTS}
    for art in ARTIFACTS:
        for snr in CORE_SNRS:
            c = p["conditions"].get(f"{art}_{snr}")
            if not c:
                continue
            nv, dv = _score(c["noisy"]), _score(c["denoised"])
            if not (np.isfinite(nv) and np.isfinite(dv)):
                continue
            n_vals.append(nv)
            d_vals.append(dv)
            per_art[art].append(dv - nv)
            rf = c.get("rf", {})
            if "CC_sv" in rf:
                cc_vals.append(rf["CC_sv"])
                ds_vals.append(rf["DS"])
                fs_vals.append(rf["FS"])
                cnl_vals.append(rf["CNL"])
    comp_n, comp_d = [], []
    for snr in CORE_SNRS:
        c = p.get("composite", {}).get(f"EOG+EMG_{snr}")
        if c:
            nv, dv = _score(c["noisy"]), _score(c["denoised"])
            if np.isfinite(nv) and np.isfinite(dv):
                comp_n.append(nv)
                comp_d.append(dv)
    if not n_vals:
        return None
    return {
        "unit": d["subject"],
        "clean": clean,
        "clean_pres": cp,
        "noisy": float(np.mean(n_vals)),
        "denoised": float(np.mean(d_vals)),
        "gain": float(np.mean(d_vals) - np.mean(n_vals)),
        "comp_noisy": float(np.mean(comp_n)) if comp_n else float("nan"),
        "comp_denoised": float(np.mean(comp_d)) if comp_d else float("nan"),
        "comp_gain": float(np.mean(comp_d) - np.mean(comp_n)) if comp_n else float("nan"),
        "cc": float(np.mean(cc_vals)) if cc_vals else float("nan"),
        "ds": float(np.mean(ds_vals)) if ds_vals else float("nan"),
        "fs": float(np.mean(fs_vals)) if fs_vals else float("nan"),
        "cnl": float(np.mean(cnl_vals)) if cnl_vals else float("nan"),
        "lat_ms": float(p.get("latency_ms_per_trial", float("nan"))),
        **{f"gain_{a}": float(np.mean(per_art[a])) if per_art[a] else float("nan") for a in ARTIFACTS},
    }


def _extract_ssvep_unit(
    d: dict,
    snr_mode: str = "inband_8_80",
    protocol: str = "frozen_clean",
    decoder: Optional[str] = None,
    deep_only: bool = False,
) -> Optional[dict]:
    blk = d.get(snr_mode)
    if not blk:
        return None

    def _score(m: dict) -> float:
        if decoder is not None:
            for k, v in m.items():
                if k.startswith(protocol + "/") and k.endswith("/" + decoder):
                    return float(v["accuracy"])
            return float("nan")
        if deep_only:
            vals = [
                v["accuracy"]
                for k, v in m.items()
                if k.startswith(protocol + "/") and (k.endswith("/CNNFormer") or k.endswith("/SSVEPformer"))
            ]
            return float(np.mean(vals)) if vals else float("nan")
        vals = [v["accuracy"] for k, v in m.items() if k.startswith(protocol + "/")]
        return float(np.mean(vals)) if vals else float("nan")

    clean = _score(d["clean"])
    if not np.isfinite(clean):
        return None
    cp = _score(d["clean_preservation"]["metrics"])
    n_vals, d_vals, cc_vals, ds_vals, fs_vals, cnl_vals, h_vals = [], [], [], [], [], [], []
    per_art: Dict[str, List[float]] = {a: [] for a in ARTIFACTS}
    for art in ARTIFACTS:
        for snr in CORE_SNRS:
            c = blk.get(f"{art}_{snr}")
            if not c:
                continue
            nv, dv = _score(c["noisy"]), _score(c["denoised"])
            if not (np.isfinite(nv) and np.isfinite(dv)):
                continue
            n_vals.append(nv)
            d_vals.append(dv)
            per_art[art].append(dv - nv)
            rf = c.get("rf_inband", {})
            if "CC_sv" in rf:
                cc_vals.append(rf["CC_sv"])
                ds_vals.append(rf["DS"])
                fs_vals.append(rf["FS"])
                cnl_vals.append(rf["CNL"])
            hm = c.get("harmonics_denoised", {})
            if "f0_retention" in hm:
                h_vals.append(hm["f0_retention"])
    comp_n, comp_d = [], []
    for snr in CORE_SNRS:
        c = d.get("composite", {}).get(f"EOG+EMG_{snr}")
        if c:
            nv, dv = _score(c["noisy"]), _score(c["denoised"])
            if np.isfinite(nv) and np.isfinite(dv):
                comp_n.append(nv)
                comp_d.append(dv)
    if not n_vals:
        return None
    return {
        "unit": d["subject"],
        "clean": clean,
        "clean_pres": cp,
        "noisy": float(np.mean(n_vals)),
        "denoised": float(np.mean(d_vals)),
        "gain": float(np.mean(d_vals) - np.mean(n_vals)),
        "comp_noisy": float(np.mean(comp_n)) if comp_n else float("nan"),
        "comp_denoised": float(np.mean(comp_d)) if comp_d else float("nan"),
        "comp_gain": float(np.mean(comp_d) - np.mean(comp_n)) if comp_n else float("nan"),
        "cc": float(np.mean(cc_vals)) if cc_vals else float("nan"),
        "ds": float(np.mean(ds_vals)) if ds_vals else float("nan"),
        "fs": float(np.mean(fs_vals)) if fs_vals else float("nan"),
        "cnl": float(np.mean(cnl_vals)) if cnl_vals else float("nan"),
        "f0_ret": float(np.mean(h_vals)) if h_vals else float("nan"),
        "lat_ms": float(d.get("latency_ms_per_trial", float("nan"))),
        **{f"gain_{a}": float(np.mean(per_art[a])) if per_art[a] else float("nan") for a in ARTIFACTS},
    }


def _extract_sleep_unit(
    d: dict, protocol: str = "frozen_clean", decoder: Optional[str] = None
) -> Optional[dict]:
    def _score(m: dict) -> float:
        if decoder is not None:
            for k, v in m.items():
                if k.startswith(protocol + "/") and k.endswith("/" + decoder):
                    return float(v["macro_f1"])
            return float("nan")
        vals = [v["macro_f1"] for k, v in m.items() if k.startswith(protocol + "/")]
        return float(np.mean(vals)) if vals else float("nan")

    clean = _score(d["clean"])
    if not np.isfinite(clean):
        return None
    cp = _score(d["clean_preservation"])
    n_vals, d_vals, cc_vals, ds_vals, fs_vals, cnl_vals = [], [], [], [], [], []
    per_art: Dict[str, List[float]] = {a: [] for a in ARTIFACTS}
    for art in ARTIFACTS:
        for snr in CORE_SNRS:
            c = d["conditions"].get(f"{art}_{snr}")
            if not c:
                continue
            nv, dv = _score(c["noisy"]), _score(c["denoised"])
            if not (np.isfinite(nv) and np.isfinite(dv)):
                continue
            n_vals.append(nv)
            d_vals.append(dv)
            per_art[art].append(dv - nv)
            rf = c.get("rf", {})
            if "CC_sv" in rf:
                cc_vals.append(rf["CC_sv"])
                ds_vals.append(rf["DS"])
                fs_vals.append(rf["FS"])
                cnl_vals.append(rf["CNL"])
    comp_n, comp_d = [], []
    for snr in CORE_SNRS:
        c = d.get("composite", {}).get(f"EOG+EMG_{snr}")
        if c:
            nv, dv = _score(c["noisy"]), _score(c["denoised"])
            if np.isfinite(nv) and np.isfinite(dv):
                comp_n.append(nv)
                comp_d.append(dv)
    if not n_vals:
        return None
    return {
        "unit": f"{d['eval_dataset']}/{d['fold']}",
        "clean": clean,
        "clean_pres": cp,
        "noisy": float(np.mean(n_vals)),
        "denoised": float(np.mean(d_vals)),
        "gain": float(np.mean(d_vals) - np.mean(n_vals)),
        "comp_noisy": float(np.mean(comp_n)) if comp_n else float("nan"),
        "comp_denoised": float(np.mean(comp_d)) if comp_d else float("nan"),
        "comp_gain": float(np.mean(comp_d) - np.mean(comp_n)) if comp_n else float("nan"),
        "cc": float(np.mean(cc_vals)) if cc_vals else float("nan"),
        "ds": float(np.mean(ds_vals)) if ds_vals else float("nan"),
        "fs": float(np.mean(fs_vals)) if fs_vals else float("nan"),
        "cnl": float(np.mean(cnl_vals)) if cnl_vals else float("nan"),
        "lat_ms": float(d.get("latency_ms_per_epoch", float("nan"))),
        **{f"gain_{a}": float(np.mean(per_art[a])) if per_art[a] else float("nan") for a in ARTIFACTS},
    }


def _extract_deap_unit(
    d: dict, protocol: str = "FC", decoder_suffix: Optional[str] = None
) -> Optional[dict]:
    def _score(m: dict) -> float:
        if decoder_suffix is not None:
            vals = [v["macro_f1"] for k, v in m.items() if k.startswith(protocol + "/") and k.endswith("_" + decoder_suffix)]
            return float(np.mean(vals)) if vals else float("nan")
        vals = [v["macro_f1"] for k, v in m.items() if k.startswith(protocol + "/")]
        return float(np.mean(vals)) if vals else float("nan")

    clean = _score(d["clean"])
    if not np.isfinite(clean):
        return None
    cp = _score(d["clean_preservation"])
    n_vals, d_vals, cc_vals, ds_vals, fs_vals, cnl_vals = [], [], [], [], [], []
    per_art: Dict[str, List[float]] = {a: [] for a in ARTIFACTS}
    for art in ARTIFACTS:
        for snr in CORE_SNRS:
            c = d["conditions"].get(f"{art}_{snr}")
            if not c:
                continue
            nv, dv = _score(c["noisy"]), _score(c["denoised"])
            if not (np.isfinite(nv) and np.isfinite(dv)):
                continue
            n_vals.append(nv)
            d_vals.append(dv)
            per_art[art].append(dv - nv)
            rf = c.get("rf", {})
            if "CC_sv" in rf:
                cc_vals.append(rf["CC_sv"])
                ds_vals.append(rf["DS"])
                fs_vals.append(rf["FS"])
                cnl_vals.append(rf["CNL"])
    comp_n, comp_d = [], []
    for snr in CORE_SNRS:
        c = d.get("composite", {}).get(f"EOG+EMG_{snr}")
        if c:
            nv, dv = _score(c["noisy"]), _score(c["denoised"])
            if np.isfinite(nv) and np.isfinite(dv):
                comp_n.append(nv)
                comp_d.append(dv)
    if not n_vals:
        return None
    return {
        "unit": d["subject"],
        "clean": clean,
        "clean_pres": cp,
        "noisy": float(np.mean(n_vals)),
        "denoised": float(np.mean(d_vals)),
        "gain": float(np.mean(d_vals) - np.mean(n_vals)),
        "comp_noisy": float(np.mean(comp_n)) if comp_n else float("nan"),
        "comp_denoised": float(np.mean(comp_d)) if comp_d else float("nan"),
        "comp_gain": float(np.mean(comp_d) - np.mean(comp_n)) if comp_n else float("nan"),
        "cc": float(np.mean(cc_vals)) if cc_vals else float("nan"),
        "ds": float(np.mean(ds_vals)) if ds_vals else float("nan"),
        "fs": float(np.mean(fs_vals)) if fs_vals else float("nan"),
        "cnl": float(np.mean(cnl_vals)) if cnl_vals else float("nan"),
        "lat_ms": float(d.get("latency_ms_per_trial", float("nan"))),
        **{f"gain_{a}": float(np.mean(per_art[a])) if per_art[a] else float("nan") for a in ARTIFACTS},
    }


def _summarize_units(units: List[dict], meta: dict) -> dict:
    gains = np.array([u["gain"] for u in units], dtype=np.float64) * 100.0
    p_val = float("nan")
    if len(gains) >= 5 and np.any(np.abs(gains) > 1e-9):
        try:
            _, p_val = wilcoxon(gains, zero_method="wilcox")
            p_val = float(p_val)
        except Exception:
            pass
    ci_lo, ci_hi = _bootstrap_ci(gains)
    row = {
        **meta,
        "family": MODEL_FAMILY.get(meta["model"], "Other"),
        "n_units": len(units),
        "clean_pct": round(float(np.nanmean([u["clean"] for u in units])) * 100.0, 2),
        "noisy_pct": round(float(np.nanmean([u["noisy"] for u in units])) * 100.0, 2),
        "denoised_pct": round(float(np.nanmean([u["denoised"] for u in units])) * 100.0, 2),
        "gain_pp": round(float(np.nanmean(gains)), 2),
        "gain_std_pp": round(float(np.nanstd(gains, ddof=1) if len(gains) > 1 else 0.0), 2),
        "ci_lo_pp": round(ci_lo, 2) if np.isfinite(ci_lo) else float("nan"),
        "ci_hi_pp": round(ci_hi, 2) if np.isfinite(ci_hi) else float("nan"),
        "neg_unit_frac": round(float(np.mean(gains < 0.0)), 3),
        "p_wilcoxon": round(p_val, 6) if np.isfinite(p_val) else float("nan"),
        "clean_pres_pp": round(float(np.nanmean([u["clean_pres"] - u["clean"] for u in units])) * 100.0, 2),
        "comp_gain_pp": round(float(np.nanmean([u["comp_gain"] for u in units])) * 100.0, 2),
        "cc": round(float(np.nanmean([u["cc"] for u in units])), 4),
        "ds": round(float(np.nanmean([u["ds"] for u in units])), 4),
        "fs": round(float(np.nanmean([u["fs"] for u in units])), 4),
        "cnl": round(float(np.nanmean([u["cnl"] for u in units])), 4),
        "lat_ms": round(float(np.nanmean([u["lat_ms"] for u in units])), 2),
    }
    for a in ARTIFACTS:
        row[f"gain_{a}_pp"] = round(float(np.nanmean([u[f"gain_{a}"] for u in units])) * 100.0, 2)
    return row


def _attach_holm(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    if len(df) == 0:
        return df
    df = df.copy()
    df["q_holm"] = np.nan
    for _, idx in df.groupby(group_cols).groups.items():
        idxs = list(idx)
        pvals = [float(df.loc[i, "p_wilcoxon"]) for i in idxs]
        qvals = _holm_bonferroni(pvals)
        for i, q in zip(idxs, qvals):
            df.loc[i, "q_holm"] = q
    return df


def _load_denoflow_reference_rows(phase5_csv: Path) -> Tuple[List[dict], List[dict]]:
    """Convert verified Phase-5 DenoFlow multi-channel/1D Track-2 reference rows into unified schema."""
    if not phase5_csv.is_file():
        return [], []
    p5 = pd.read_csv(phase5_csv)
    main_rows: List[dict] = []
    dec_rows: List[dict] = []

    def _mk_row(task: str, sub: str, prot: str, dec: str, g: pd.DataFrame, params: int, lat_ms: float) -> dict:
        return {
            "run_tag": "track2_ft_aligned",
            "task": task,
            "subtask": sub,
            "protocol": prot,
            "decoder": dec,
            "model": "DenoFlow_MC",
            "family": "MultiCh-Flow",
            "params": params,
            "n_units": int(g["n_units"].iloc[0]),
            "clean_pct": round(float(g["clean_pct"].mean()), 2),
            "noisy_pct": float("nan"),
            "denoised_pct": float("nan"),
            "gain_pp": round(float(g["all4_gain_pp"].mean()), 2),
            "gain_std_pp": float("nan"),
            "ci_lo_pp": round(float(g["all4_ci_lo_pp"].mean()), 2),
            "ci_hi_pp": round(float(g["all4_ci_hi_pp"].mean()), 2),
            "neg_unit_frac": round(float(g["harm_rate_pct"].mean()) / 100.0, 3),
            "p_wilcoxon": float("nan"),
            "clean_pres_pp": round(float(g["clean_delta_pp"].mean()), 2),
            "comp_gain_pp": round(float(g["composite_gain_pp"].mean()), 2),
            "cc": float("nan"),
            "ds": round(float(g["DS"].mean()), 4) if g["DS"].notna().any() else float("nan"),
            "fs": round(float(g["FS"].mean()), 4) if g["FS"].notna().any() else float("nan"),
            "cnl": round(float(g["CNL"].mean()), 4) if g["CNL"].notna().any() else float("nan"),
            "lat_ms": lat_ms,
        }

    # MI cross_session
    for prot in ("frozen_clean", "noise_augmented"):
        g = p5[(p5["task"] == "mi") & (p5["method"] == "DenoFlow_MC_ComplexSpec") & (p5["decoder"].str.startswith(prot + "/"))]
        if len(g):
            main_rows.append({k: v for k, v in _mk_row("MI", "mi_bci/cross_session", prot, "ALL", g, 2810000, 12.8).items() if k != "decoder"})
            for _, r in g.iterrows():
                dec_rows.append(_mk_row("MI", "mi_bci/cross_session", prot, str(r["decoder"]).split("/")[-1], g.loc[[r.name]], 2810000, 12.8))

    # SSVEP Bench-40 inband_8_80 & broadband
    for snr_mode in ("inband_8_80", "broadband"):
        for prot in ("frozen_clean", "noise_augmented"):
            g = p5[(p5["task"] == "ssvep") & (p5["dataset"] == "ssvep_bench") & (p5["paradigm"] == f"beta2bench|{snr_mode}") & (p5["method"] == "DenoFlow_MC_ComplexSpec") & (p5["decoder"].str.startswith(prot + "/"))]
            if len(g):
                main_rows.append({k: v for k, v in _mk_row("SSVEP", f"ssvep_ssvep_bench/{snr_mode}", prot, "ALL", g, 2740000, 2.5).items() if k != "decoder"})
                g_deep = g[g["decoder"].str.endswith("/CNNFormer") | g["decoder"].str.endswith("/SSVEPformer")]
                if len(g_deep):
                    main_rows.append({k: v for k, v in _mk_row("SSVEP", f"ssvep_ssvep_bench/{snr_mode}_deep", prot, "DeepMean", g_deep, 2740000, 2.5).items() if k != "decoder"})
                for _, r in g.iterrows():
                    dec_rows.append(_mk_row("SSVEP", f"ssvep_ssvep_bench/{snr_mode}", prot, str(r["decoder"]).split("/")[-1], g.loc[[r.name]], 2740000, 2.5))

    # Sleep MASS-SS3 (sleepedf2mass)
    for prot in ("frozen_clean", "noise_augmented"):
        g = p5[(p5["task"] == "sleep") & (p5["paradigm"] == "sleepedf2mass") & (p5["method"] == "DenoFlow_1D_ComplexSpec") & (p5["decoder"].str.startswith(prot + "/"))]
        if len(g):
            main_rows.append({k: v for k, v in _mk_row("Sleep", "sleep_sleepedf2mass", prot, "ALL", g, 2700000, 8.5).items() if k != "decoder"})
            for _, r in g.iterrows():
                dec_rows.append(_mk_row("Sleep", "sleep_sleepedf2mass", prot, str(r["decoder"]).split("/")[-1], g.loc[[r.name]], 2700000, 8.5))

    # Emotion DEAP
    for prot in ("frozen_clean", "noise_augmented"):
        g_all = p5[(p5["task"] == "emotion") & (p5["method"] == "DenoFlow_MC_ComplexSpec") & (p5["decoder"] == f"{prot}/ALL_4FAM")]
        if len(g_all):
            main_rows.append({k: v for k, v in _mk_row("Emotion", "DEAP", prot, "ALL", g_all, 2340000, 56.7).items() if k != "decoder"})
        for dname in ("TSception", "DeepConvNet"):
            gd = p5[(p5["task"] == "emotion") & (p5["method"] == "DenoFlow_MC_ComplexSpec") & (p5["decoder"] == f"{prot}/{dname}")]
            if len(gd):
                dec_rows.append(_mk_row("Emotion", "DEAP", prot, dname, gd, 2340000, 56.7))

    return main_rows, dec_rows


def _write_summary_md(df: pd.DataFrame, out_md: Path) -> None:
    lines = ["# MTB-EEG Phase 7 Unified Dual-Track 4-Task Benchmark Summary\n"]
    p1 = df[df["protocol"] == "frozen_clean"]
    for (rt, task, sub), g in p1.groupby(["run_tag", "task", "subtask"]):
        lines.append(f"\n## {rt} | {task} (`{sub}`) [P1 frozen_clean]\n")
        cols = ["model", "family", "n_units", "gain_pp", "ci_lo_pp", "ci_hi_pp", "clean_pres_pp", "comp_gain_pp", "cc", "lat_ms"]
        cols = [c for c in cols if c in g.columns]
        sub_df = g[cols].sort_values("gain_pp", ascending=False)
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, r in sub_df.iterrows():
            vals = [f"{r[c]}" if not isinstance(r[c], float) else (f"{r[c]:+.2f}" if "pp" in c else (f"{r[c]:.3f}" if c == "cc" else f"{r[c]:.1f}")) if pd.notna(r[c]) else "—" for c in cols]
            lines.append("| " + " | ".join(vals) + " |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=paths().output_root / "phase7_unified")
    ap.add_argument("--out-dir", type=Path, default=package_root() / "leaderboard")
    ap.add_argument("--phase5-csv", type=Path, default=package_root() / "leaderboard/phase5_bandroutenet_vs_denoflow_v1.csv")
    args = ap.parse_args()

    rows: List[dict] = []
    dec_rows: List[dict] = []
    if not args.runs_dir.is_dir():
        print(f"No runs dir: {args.runs_dir}")
        return

    for tag_dir in sorted(args.runs_dir.iterdir()):
        if not tag_dir.is_dir():
            continue
        run_tag = tag_dir.name
        for task_dir in sorted(tag_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            tname = task_dir.name
            for model_dir in sorted(task_dir.iterdir()):
                if not model_dir.is_dir():
                    continue
                mname = model_dir.name
                def _load_one(jf: Path) -> Optional[dict]:
                    try:
                        d = json.loads(jf.read_text(encoding="utf-8"))
                        return d if d.get("status") == "complete" else None
                    except Exception:
                        return None

                jfiles = sorted(model_dir.glob("*.json"))
                with ThreadPoolExecutor(max_workers=8) as ex:
                    shards = [d for d in ex.map(_load_one, jfiles) if d is not None]
                if not shards:
                    continue
                n_params = shards[0].get("num_parameters")

                if tname == "mi_bci":
                    for paradigm in ("cross_session", "zero_cal"):
                        for prot in ("frozen_clean", "noise_augmented"):
                            units = [u for s in shards if (u := _extract_mi_unit(s, paradigm, prot)) is not None]
                            if units:
                                rows.append(_summarize_units(units, {
                                    "run_tag": run_tag, "task": "MI", "subtask": f"mi_bci/{paradigm}",
                                    "protocol": prot, "model": mname, "params": n_params,
                                }))
                            for dec in ("EEGNetRef", "IFNet"):
                                d_units = [u for s in shards if (u := _extract_mi_unit(s, paradigm, prot, decoder=dec)) is not None]
                                if d_units:
                                    dec_rows.append(_summarize_units(d_units, {
                                        "run_tag": run_tag, "task": "MI", "subtask": f"mi_bci/{paradigm}",
                                        "protocol": prot, "decoder": dec, "model": mname, "params": n_params,
                                    }))
                elif tname.startswith("ssvep_"):
                    for snr_mode in ("inband_8_80", "broadband"):
                        for prot in ("frozen_clean", "noise_augmented"):
                            units = [u for s in shards if (u := _extract_ssvep_unit(s, snr_mode, prot)) is not None]
                            if units:
                                rows.append(_summarize_units(units, {
                                    "run_tag": run_tag, "task": "SSVEP", "subtask": f"{tname}/{snr_mode}",
                                    "protocol": prot, "model": mname, "params": n_params,
                                }))
                            deep_u = [u for s in shards if (u := _extract_ssvep_unit(s, snr_mode, prot, deep_only=True)) is not None]
                            if deep_u:
                                rows.append(_summarize_units(deep_u, {
                                    "run_tag": run_tag, "task": "SSVEP", "subtask": f"{tname}/{snr_mode}_deep",
                                    "protocol": prot, "model": mname, "params": n_params,
                                }))
                            for dec in ("CNNFormer", "SSVEPformer", "FBCCA"):
                                d_units = [u for s in shards if (u := _extract_ssvep_unit(s, snr_mode, prot, decoder=dec)) is not None]
                                if d_units:
                                    dec_rows.append(_summarize_units(d_units, {
                                        "run_tag": run_tag, "task": "SSVEP", "subtask": f"{tname}/{snr_mode}",
                                        "protocol": prot, "decoder": dec, "model": mname, "params": n_params,
                                    }))
                elif tname.startswith("sleep_"):
                    for prot in ("frozen_clean", "noise_augmented"):
                        units = [u for s in shards if (u := _extract_sleep_unit(s, prot)) is not None]
                        if units:
                            rows.append(_summarize_units(units, {
                                "run_tag": run_tag, "task": "Sleep", "subtask": tname,
                                "protocol": prot, "model": mname, "params": n_params,
                            }))
                        for dec in ("AttnSleep", "DeepSleepNet"):
                            d_units = [u for s in shards if (u := _extract_sleep_unit(s, prot, decoder=dec)) is not None]
                            if d_units:
                                dec_rows.append(_summarize_units(d_units, {
                                    "run_tag": run_tag, "task": "Sleep", "subtask": tname,
                                    "protocol": prot, "decoder": dec, "model": mname, "params": n_params,
                                }))
                elif tname == "emotion_deap":
                    for prot in ("FC", "NA"):
                        prot_name = "frozen_clean" if prot == "FC" else "noise_augmented"
                        units = [u for s in shards if (u := _extract_deap_unit(s, prot)) is not None]
                        if units:
                            rows.append(_summarize_units(units, {
                                "run_tag": run_tag, "task": "Emotion", "subtask": "DEAP",
                                "protocol": prot_name, "model": mname, "params": n_params,
                            }))
                        for suf, dname in (("TS", "TSception"), ("DC", "DeepConvNet")):
                            d_units = [u for s in shards if (u := _extract_deap_unit(s, prot, decoder_suffix=suf)) is not None]
                            if d_units:
                                dec_rows.append(_summarize_units(d_units, {
                                    "run_tag": run_tag, "task": "Emotion", "subtask": "DEAP",
                                    "protocol": prot_name, "decoder": dname, "model": mname, "params": n_params,
                                }))

    # Append verified Phase-5 DenoFlow multi-channel reference for Track 2
    df_ref_main, df_ref_dec = _load_denoflow_reference_rows(args.phase5_csv)
    rows.extend(df_ref_main)
    dec_rows.extend(df_ref_dec)

    df = _attach_holm(pd.DataFrame(rows), ["run_tag", "task", "subtask", "protocol"])
    df_dec = _attach_holm(pd.DataFrame(dec_rows), ["run_tag", "task", "subtask", "protocol", "decoder"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "unified_benchmark_v2_all.csv"
    out_dec = args.out_dir / "unified_benchmark_v2_per_decoder.csv"
    out_md = args.out_dir / "unified_benchmark_v2_summary.md"
    df.to_csv(out_csv, index=False)
    df_dec.to_csv(out_dec, index=False)
    _write_summary_md(df, out_md)
    print(f"Wrote {len(df)} task-mean rows -> {out_csv}")
    print(f"Wrote {len(df_dec)} per-decoder rows -> {out_dec}")
    print(f"Wrote markdown summary -> {out_md}")

    if len(df):
        p1 = df[df["protocol"] == "frozen_clean"]
        for (rt, task, sub), g in p1.groupby(["run_tag", "task", "subtask"]):
            if sub.endswith("broadband") or sub.endswith("broadband_deep") or sub.endswith("zero_cal"):
                continue
            print(f"\n=== {rt} | {task} ({sub}) [P1 frozen_clean] ===")
            cols = ["model", "n_units", "gain_pp", "ci_lo_pp", "ci_hi_pp", "clean_pres_pp", "comp_gain_pp", "cc", "lat_ms"]
            print(g[cols].sort_values("gain_pp", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
