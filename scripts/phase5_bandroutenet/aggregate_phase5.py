"""Phase 5 Aggregator: Head-to-Head Comparison & 2x2 Factorial Disentanglement of
BandRouteNet (TriX-EEG #1) vs. Multi-Channel DenoFlow-ComplexSpec Across All 4 MTB-EEG Tasks.

Reads completed shards from:
  - runs/phase5_bandroutenet/mi_bci/*.json                      (BandRouteNet_TaskBlind MI LOSO)
  - runs/phase5_bandroutenet/ssvep/*/eval_subjects/*.json       (BandRouteNet_TaskBlind SSVEP)
  - runs/phase5_bandroutenet/sleep/*/eval_folds/*.json          (BandRouteNet_TaskBlind Sleep)
  - runs/phase5_bandroutenet/emotion_deap/*/*.json              (DenoFlow_MC & BandRouteNet_TaskBlind DEAP)
  - runs/phase5_bandroutenet/eegdenoisenet_oracle/*/*.json      (BandRouteNet_EEGDN_Oracle zero-shot)
  - runs/phase5_bandroutenet_cspec/mi_bci/*.json                (BandRouteNet_TaskBlind_ComplexSpec MI LOSO)
  - runs/phase5_bandroutenet_cspec/ssvep/*/eval_subjects/*.json (BandRouteNet_TaskBlind_ComplexSpec SSVEP)
  - runs/phase5_bandroutenet_cspec/sleep/*/eval_folds/*.json    (BandRouteNet_TaskBlind_ComplexSpec Sleep)
and joins paired subject/fold shards from Phase 3 (runs/ssvep_denoflow_audit, runs/denoflow_cross_task)
to compute 5,000x paired cluster bootstrap 95% CIs and two-sided Wilcoxon signed-rank p-values.

Writes:
  - leaderboard/phase5_bandroutenet_vs_denoflow_v1.csv
  - leaderboard/phase5_bandroutenet_vs_denoflow_v1.md
  - leaderboard/phase5_paired_stats_v1.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
CORE_SNRS = (-5.0, 0.0, 5.0)


def _mean(vals: List[float]) -> float:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    return float(arr.mean()) if arr.size else float("nan")


def _boot_ci(vals: List[float], n_boot: int = 5000, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    if arr.size == 1:
        v = float(arr[0])
        return v, v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _harm_rate(vals: List[float]) -> float:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    return float(np.mean(arr < 0.0) * 100.0) if arr.size else float("nan")


def _fmt(v: float, signed: bool = False, digits: int = 2) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _load_complete(folder: Path) -> List[Tuple[str, dict]]:
    if not folder.is_dir():
        return []
    out = []
    for p in sorted(folder.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("status") == "complete":
            out.append((p.name, d))
    return out


def agg_mi(run_dir: Path, cspec_dir: Path, runs_root: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for mname, folder in [
        ("DenoFlow_MC_ComplexSpec", runs_root / "phase3" / "cross_task_denoflow" / "mi_bci"),
        ("BandRouteNet_TaskBlind", run_dir / "mi_bci"),
        ("BandRouteNet_TaskBlind_ComplexSpec", cspec_dir / "mi_bci"),
    ]:
        shards = _load_complete(folder)
        if not shards:
            continue
        for par in ("cross_session", "zero_cal"):
            dec_keys = sorted({k for _, s in shards for k in s.get("paradigms", {}).get(par, {}).get("clean", {}).keys()})
            for dk in dec_keys:
                clean_l, cp_l, g4_l, gcomp_l, lat_l = [], [], [], [], []
                ds_l, fs_l, cnl_l, cleak_l = [], [], [], []
                for _, s in shards:
                    pb = s.get("paradigms", {}).get(par)
                    if not pb or dk not in pb.get("clean", {}):
                        continue
                    c = float(pb["clean"][dk]["balanced_accuracy"])
                    cp = float(pb["clean_preservation"][dk]["balanced_accuracy"])
                    clean_l.append(c * 100.0)
                    cp_l.append((cp - c) * 100.0)
                    if "latency_ms_per_trial" in pb:
                        lat_l.append(float(pb["latency_ms_per_trial"]))
                    if "clean_signal" in pb:
                        cleak_l.append(float(pb["clean_signal"].get("clean_norm_leakage", float("nan"))))
                    u4, ucomp = [], []
                    for ck, cd in pb.get("conditions", {}).items():
                        if dk in cd.get("noisy", {}) and dk in cd.get("denoised", {}):
                            u4.append((float(cd["denoised"][dk]["balanced_accuracy"]) - float(cd["noisy"][dk]["balanced_accuracy"])) * 100.0)
                        if "rf" in cd:
                            ds_l.append(float(cd["rf"].get("DS", float("nan"))))
                            fs_l.append(float(cd["rf"].get("FS", float("nan"))))
                            cnl_l.append(float(cd["rf"].get("CNL", float("nan"))))
                    for ck, cd in pb.get("composite", {}).items():
                        if dk in cd.get("noisy", {}) and dk in cd.get("denoised", {}):
                            ucomp.append((float(cd["denoised"][dk]["balanced_accuracy"]) - float(cd["noisy"][dk]["balanced_accuracy"])) * 100.0)
                    if u4:
                        g4_l.append(_mean(u4))
                    if ucomp:
                        gcomp_l.append(_mean(ucomp))
                m4, lo4, hi4 = _boot_ci(g4_l)
                rows.append({
                    "task": "mi", "dataset": "mi_bci", "paradigm": par, "method": mname,
                    "decoder": dk, "n_units": len(clean_l), "clean_pct": round(_mean(clean_l), 3),
                    "clean_delta_pp": round(_mean(cp_l), 3), "all4_gain_pp": round(m4, 3),
                    "all4_ci_lo_pp": round(lo4, 3), "all4_ci_hi_pp": round(hi4, 3),
                    "harm_rate_pct": round(_harm_rate(g4_l), 1),
                    "composite_gain_pp": round(_mean(gcomp_l), 3), "DS": round(_mean(ds_l), 4),
                    "FS": round(_mean(fs_l), 4), "CNL": round(_mean(cnl_l), 4),
                    "clean_norm_leak": round(_mean(cleak_l), 4), "latency_ms": round(_mean(lat_l), 2),
                })

    eshards = _load_complete(run_dir / "eegdenoisenet_oracle" / "mi_bci")
    if eshards:
        dec_keys = sorted({k for _, s in eshards for k in s.get("clean", {}).keys()})
        for dk in dec_keys:
            clean_l, cp_l, g4_l, gcomp_u, ds_l, fs_l, cnl_l, cleak_l = [], [], [], [], [], [], [], []
            for _, s in eshards:
                if dk not in s.get("clean", {}):
                    continue
                c = float(s["clean"][dk]["balanced_accuracy"])
                cp = float(s["clean_preservation"][dk]["balanced_accuracy"])
                clean_l.append(c * 100.0); cp_l.append((cp - c) * 100.0)
                cleak_l.append(float(s.get("clean_signal", {}).get("clean_norm_leakage", float("nan"))))
                u4, uc = [], []
                for ck, cd in s.get("conditions", {}).items():
                    if dk in cd.get("noisy", {}) and dk in cd.get("denoised", {}):
                        u4.append((float(cd["denoised"][dk]["balanced_accuracy"]) - float(cd["noisy"][dk]["balanced_accuracy"])) * 100.0)
                    if "rf" in cd:
                        ds_l.append(float(cd["rf"].get("DS", float("nan"))))
                        fs_l.append(float(cd["rf"].get("FS", float("nan"))))
                        cnl_l.append(float(cd["rf"].get("CNL", float("nan"))))
                if u4:
                    g4_l.append(_mean(u4))
                for ck, cd in s.get("composite", {}).items():
                    if dk in cd.get("noisy", {}) and dk in cd.get("denoised", {}):
                        uc.append((float(cd["denoised"][dk]["balanced_accuracy"]) - float(cd["noisy"][dk]["balanced_accuracy"])) * 100.0)
                if uc:
                    gcomp_u.append(_mean(uc))
            m4, lo4, hi4 = _boot_ci(g4_l)
            rows.append({
                "task": "mi", "dataset": "mi_bci", "paradigm": "cross_session", "method": "BandRouteNet_EEGDN_Oracle",
                "decoder": dk, "n_units": len(clean_l), "clean_pct": round(_mean(clean_l), 3),
                "clean_delta_pp": round(_mean(cp_l), 3), "all4_gain_pp": round(m4, 3),
                "all4_ci_lo_pp": round(lo4, 3), "all4_ci_hi_pp": round(hi4, 3),
                "harm_rate_pct": round(_harm_rate(g4_l), 1),
                "composite_gain_pp": round(_mean(gcomp_u), 3), "DS": round(_mean(ds_l), 4),
                "FS": round(_mean(fs_l), 4), "CNL": round(_mean(cnl_l), 4),
                "clean_norm_leak": round(_mean(cleak_l), 4), "latency_ms": float("nan"),
            })
    return rows


def agg_ssvep(run_dir: Path, cspec_dir: Path, runs_root: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    specs = [
        ("DenoFlow_MC_Flow_MSE", "beta2bench", "ssvep_bench", runs_root / "phase3" / "ssvep_denoflow_cross" / "beta2bench" / "V2_DenoFlow_MC_Flow" / "eval_subjects"),
        ("DenoFlow_MC_ComplexSpec", "beta2bench", "ssvep_bench", runs_root / "phase3" / "ssvep_denoflow_cross" / "beta2bench" / "V3_DenoFlow_MC_ComplexSpec" / "eval_subjects"),
        ("BandRouteNet_TaskBlind", "beta2bench", "ssvep_bench", run_dir / "ssvep" / "beta2bench" / "eval_subjects"),
        ("BandRouteNet_TaskBlind_ComplexSpec", "beta2bench", "ssvep_bench", cspec_dir / "ssvep" / "beta2bench" / "eval_subjects"),
        ("DenoFlow_MC_Flow_MSE", "bench2beta", "ssvep_beta", runs_root / "phase3" / "ssvep_denoflow_cross" / "bench2beta" / "V2_DenoFlow_MC_Flow" / "eval_subjects"),
        ("DenoFlow_MC_ComplexSpec", "bench2beta", "ssvep_beta", runs_root / "phase3" / "ssvep_denoflow_cross" / "bench2beta" / "V3_DenoFlow_MC_ComplexSpec" / "eval_subjects"),
        ("BandRouteNet_TaskBlind", "bench2beta", "ssvep_beta", run_dir / "ssvep" / "bench2beta" / "eval_subjects"),
        ("BandRouteNet_TaskBlind_ComplexSpec", "bench2beta", "ssvep_beta", cspec_dir / "ssvep" / "bench2beta" / "eval_subjects"),
        ("BandRouteNet_EEGDN_Oracle", "eegdn_zero_shot", "ssvep_bench", run_dir / "eegdenoisenet_oracle" / "ssvep_bench"),
    ]
    for mname, direction, eval_ds, folder in specs:
        shards = _load_complete(folder)
        if not shards:
            continue
        dec_keys = sorted({k for _, s in shards for k in s.get("clean", {}).keys()})
        for mode_name in ("broadband", "inband_8_80"):
            for dk in dec_keys:
                clean_l, cp_l, g4_l, gcomp_l, lat_l = [], [], [], [], []
                ds_l, fs_l, cnl_l, cnl_h4_l, cleak_l, h_f0, h_h4 = [], [], [], [], [], [], []
                for _, s in shards:
                    if dk not in s.get("clean", {}):
                        continue
                    c = float(s["clean"][dk]["balanced_accuracy"])
                    cp = float(s["clean_preservation"]["metrics"][dk]["balanced_accuracy"])
                    clean_l.append(c * 100.0); cp_l.append((cp - c) * 100.0)
                    if "latency_ms_per_trial" in s:
                        lat_l.append(float(s["latency_ms_per_trial"]))
                    hrm = s["clean_preservation"].get("harmonics", {})
                    if "h1" in hrm:
                        h_f0.append(float(hrm["h1"]))
                    if "h4" in hrm:
                        h_h4.append(float(hrm["h4"]))
                    rf_c = s["clean_preservation"].get("rf_inband", {})
                    if rf_c:
                        cleak_l.append(float(rf_c.get("clean_norm_leakage", float("nan"))))
                    u4 = []
                    for ck, cd in s.get(mode_name, {}).items():
                        snr_val = float(ck.rsplit("_", 1)[-1].replace("dB", ""))
                        if snr_val not in CORE_SNRS:
                            continue
                        if dk in cd.get("noisy", {}) and dk in cd.get("denoised", {}):
                            u4.append((float(cd["denoised"][dk]["balanced_accuracy"]) - float(cd["noisy"][dk]["balanced_accuracy"])) * 100.0)
                        if "rf_inband" in cd:
                            ds_l.append(float(cd["rf_inband"].get("DS", float("nan"))))
                            fs_l.append(float(cd["rf_inband"].get("FS", float("nan"))))
                            cnl_l.append(float(cd["rf_inband"].get("CNL", float("nan"))))
                            cnl_h4_l.append(float(cd["rf_inband"].get("CNL_h4_48_80", float("nan"))))
                    if u4:
                        g4_l.append(_mean(u4))
                    ucomp = []
                    for ck, cd in s.get("composite", {}).items():
                        if dk in cd.get("noisy", {}) and dk in cd.get("denoised", {}):
                            ucomp.append((float(cd["denoised"][dk]["balanced_accuracy"]) - float(cd["noisy"][dk]["balanced_accuracy"])) * 100.0)
                    if ucomp:
                        gcomp_l.append(_mean(ucomp))
                m4, lo4, hi4 = _boot_ci(g4_l)
                rows.append({
                    "task": "ssvep", "dataset": eval_ds, "paradigm": f"{direction}|{mode_name}", "method": mname,
                    "decoder": dk, "n_units": len(clean_l), "clean_pct": round(_mean(clean_l), 3),
                    "clean_delta_pp": round(_mean(cp_l), 3), "all4_gain_pp": round(m4, 3),
                    "all4_ci_lo_pp": round(lo4, 3), "all4_ci_hi_pp": round(hi4, 3),
                    "harm_rate_pct": round(_harm_rate(g4_l), 1),
                    "composite_gain_pp": round(_mean(gcomp_l), 3), "DS": round(_mean(ds_l), 4),
                    "FS": round(_mean(fs_l), 4), "CNL": round(_mean(cnl_l), 4),
                    "CNL_h4": round(_mean(cnl_h4_l), 4), "clean_norm_leak": round(_mean(cleak_l), 4),
                    "harm_f0": round(_mean(h_f0), 4), "harm_4f0": round(_mean(h_h4), 4),
                    "latency_ms": round(_mean(lat_l), 2),
                })
    return rows


def agg_sleep(run_dir: Path, cspec_dir: Path, runs_root: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    specs = [
        ("DenoFlow_1D_ComplexSpec", "sleepedf2mass", "mass_ss3", runs_root / "phase3" / "cross_task_denoflow" / "sleep" / "sleepedf2mass" / "eval_folds"),
        ("BandRouteNet_TaskBlind", "sleepedf2mass", "mass_ss3", run_dir / "sleep" / "sleepedf2mass" / "eval_folds"),
        ("BandRouteNet_TaskBlind_ComplexSpec", "sleepedf2mass", "mass_ss3", cspec_dir / "sleep" / "sleepedf2mass" / "eval_folds"),
        ("DenoFlow_1D_ComplexSpec", "mass2sleepedf", "sleepedf78", runs_root / "phase3" / "cross_task_denoflow" / "sleep" / "mass2sleepedf" / "eval_folds"),
        ("BandRouteNet_TaskBlind", "mass2sleepedf", "sleepedf78", run_dir / "sleep" / "mass2sleepedf" / "eval_folds"),
        ("BandRouteNet_EEGDN_Oracle", "eegdn_zero_shot", "mass_ss3", run_dir / "eegdenoisenet_oracle" / "sleep_mass_ss3"),
    ]
    for mname, direction, eval_ds, folder in specs:
        shards = _load_complete(folder)
        if not shards:
            continue
        dec_keys = sorted({k for _, s in shards for k in s.get("clean", {}).keys()})
        for dk in dec_keys:
            clean_l, cp_l, g4_l, gcomp_l, lat_l = [], [], [], [], []
            ds_l, fs_l, cnl_l, cnl_d_l, cleak_l = [], [], [], [], []
            for _, s in shards:
                if dk not in s.get("clean", {}):
                    continue
                c = float(s["clean"][dk]["macro_f1"])
                cp = float(s["clean_preservation"][dk]["macro_f1"])
                clean_l.append(c * 100.0); cp_l.append((cp - c) * 100.0)
                if "latency_ms_per_epoch" in s:
                    lat_l.append(float(s["latency_ms_per_epoch"]))
                cleak_l.append(float(s.get("clean_signal", {}).get("clean_norm_leakage", float("nan"))))
                u4, ucomp = [], []
                for ck, cd in s.get("conditions", {}).items():
                    if dk in cd.get("noisy", {}) and dk in cd.get("denoised", {}):
                        u4.append((float(cd["denoised"][dk]["macro_f1"]) - float(cd["noisy"][dk]["macro_f1"])) * 100.0)
                    if "rf" in cd:
                        ds_l.append(float(cd["rf"].get("DS", float("nan"))))
                        fs_l.append(float(cd["rf"].get("FS", float("nan"))))
                        cnl_l.append(float(cd["rf"].get("CNL", float("nan"))))
                        cnl_d_l.append(float(cd["rf"].get("CNL_delta", float("nan"))))
                for ck, cd in s.get("composite", {}).items():
                    if dk in cd.get("noisy", {}) and dk in cd.get("denoised", {}):
                        ucomp.append((float(cd["denoised"][dk]["macro_f1"]) - float(cd["noisy"][dk]["macro_f1"])) * 100.0)
                if u4:
                    g4_l.append(_mean(u4))
                if ucomp:
                    gcomp_l.append(_mean(ucomp))
            m4, lo4, hi4 = _boot_ci(g4_l)
            rows.append({
                "task": "sleep", "dataset": eval_ds, "paradigm": direction, "method": mname,
                "decoder": dk, "n_units": len(clean_l), "clean_pct": round(_mean(clean_l), 3),
                "clean_delta_pp": round(_mean(cp_l), 3), "all4_gain_pp": round(m4, 3),
                "all4_ci_lo_pp": round(lo4, 3), "all4_ci_hi_pp": round(hi4, 3),
                "harm_rate_pct": round(_harm_rate(g4_l), 1),
                "composite_gain_pp": round(_mean(gcomp_l), 3), "DS": round(_mean(ds_l), 4),
                "FS": round(_mean(fs_l), 4), "CNL": round(_mean(cnl_l), 4),
                "CNL_delta": round(_mean(cnl_d_l), 4), "clean_norm_leak": round(_mean(cleak_l), 4),
                "latency_ms": round(_mean(lat_l), 2),
            })
    return rows


def agg_deap(run_dir: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for mname in ("DenoFlow_MC_ComplexSpec", "BandRouteNet_TaskBlind"):
        shards = _load_complete(run_dir / "emotion_deap" / mname)
        if not shards:
            continue
        arm_keys = sorted({k for _, s in shards for k in s.get("clean", {}).keys()})
        for prot_tag, prot_label in (("FC", "frozen_clean"), ("NA", "noise_augmented")):
            matching = [k for k in arm_keys if k.startswith(f"{prot_tag}/")]
            for group_name, keys in [
                (f"{prot_label}/ALL_4FAM", matching),
                (f"{prot_label}/TSception", [k for k in matching if k.endswith("_TS")]),
                (f"{prot_label}/DeepConvNet", [k for k in matching if k.endswith("_DC")]),
            ]:
                if not keys:
                    continue
                clean_l, cp_l, g4_l, gcomp_l, lat_l = [], [], [], [], []
                ds_l, fs_l, cnl_l, cleak_l = [], [], [], []
                for _, s in shards:
                    c = _mean([float(s["clean"][k]) for k in keys if k in s["clean"]])
                    cp = _mean([float(s["clean_preservation"][k]) for k in keys if k in s["clean_preservation"]])
                    clean_l.append(c * 100.0); cp_l.append((cp - c) * 100.0)
                    if "latency_ms_per_trial" in s:
                        lat_l.append(float(s["latency_ms_per_trial"]))
                    cleak_l.append(float(s.get("clean_signal", {}).get("clean_norm_leakage", float("nan"))))
                    u4, ucomp = [], []
                    for ck, cd in s.get("conditions", {}).items():
                        gn = _mean([(float(cd["denoised"][k]) - float(cd["noisy"][k])) * 100.0 for k in keys if k in cd["noisy"] and k in cd["denoised"]])
                        u4.append(gn)
                        if "rf" in cd:
                            ds_l.append(float(cd["rf"].get("DS", float("nan"))))
                            fs_l.append(float(cd["rf"].get("FS", float("nan"))))
                            cnl_l.append(float(cd["rf"].get("CNL", float("nan"))))
                    for ck, cd in s.get("composite", {}).items():
                        gn = _mean([(float(cd["denoised"][k]) - float(cd["noisy"][k])) * 100.0 for k in keys if k in cd["noisy"] and k in cd["denoised"]])
                        ucomp.append(gn)
                    if u4:
                        g4_l.append(_mean(u4))
                    if ucomp:
                        gcomp_l.append(_mean(ucomp))
                m4, lo4, hi4 = _boot_ci(g4_l)
                rows.append({
                    "task": "emotion", "dataset": "DEAP", "paradigm": "cross_subject_5fold", "method": mname,
                    "decoder": group_name, "n_units": len(clean_l), "clean_pct": round(_mean(clean_l), 3),
                    "clean_delta_pp": round(_mean(cp_l), 3), "all4_gain_pp": round(m4, 3),
                    "all4_ci_lo_pp": round(lo4, 3), "all4_ci_hi_pp": round(hi4, 3),
                    "harm_rate_pct": round(_harm_rate(g4_l), 1),
                    "composite_gain_pp": round(_mean(gcomp_l), 3), "DS": round(_mean(ds_l), 4),
                    "FS": round(_mean(fs_l), 4), "CNL": round(_mean(cnl_l), 4),
                    "clean_norm_leak": round(_mean(cleak_l), 4), "latency_ms": round(_mean(lat_l), 2),
                })
    return rows


def compute_paired_stats(run_dir: Path, cspec_dir: Path, runs_root: Path) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []

    def _add(comparison: str, scenario: str, a_name: str, b_name: str, a_map: Dict[str, float], b_map: Dict[str, float]) -> None:
        keys = sorted(set(a_map) & set(b_map))
        if not keys:
            return
        diffs = [a_map[k] - b_map[k] for k in keys]
        m, lo, hi = _boot_ci(diffs)
        pval = float(wilcoxon(diffs).pvalue) if len(keys) >= 6 else float("nan")
        out.append({
            "comparison": comparison,
            "scenario": scenario,
            "method_a": a_name,
            "method_b": b_name,
            "n_units": len(keys),
            "mean_a_pp": round(_mean([a_map[k] for k in keys]), 3),
            "mean_b_pp": round(_mean([b_map[k] for k in keys]), 3),
            "paired_diff_pp": round(m, 3),
            "ci95_lo_pp": round(lo, 3),
            "ci95_hi_pp": round(hi, 3),
            "wilcoxon_p": f"{pval:.3e}" if np.isfinite(pval) else "N<6_floor",
        })

    # 1. SSVEP paired subject-level comparisons (N=35, N=70)
    for dtag, df_folder, br_folder, brc_folder in [
        ("ssvep_beta2bench", runs_root / "phase3/ssvep_denoflow_cross/beta2bench/V3_DenoFlow_MC_ComplexSpec/eval_subjects", run_dir / "ssvep/beta2bench/eval_subjects", cspec_dir / "ssvep/beta2bench/eval_subjects"),
        ("ssvep_bench2beta", runs_root / "phase3/ssvep_denoflow_cross/bench2beta/V3_DenoFlow_MC_ComplexSpec/eval_subjects", run_dir / "ssvep/bench2beta/eval_subjects", cspec_dir / "ssvep/bench2beta/eval_subjects"),
    ]:
        for dk in ("frozen_clean/none/CNNFormer", "frozen_clean/none/SSVEPformer", "frozen_clean/none/FBCCA"):
            dshort = dk.split("/")[-1]
            maps = {}
            for tag, fld in [("DF_MC_CSpec", df_folder), ("BR_1D_MSE", br_folder), ("BR_1D_CSpec", brc_folder)]:
                mp = {}
                for fn, d in _load_complete(fld):
                    vals = [
                        (float(cd["denoised"][dk]["balanced_accuracy"]) - float(cd["noisy"][dk]["balanced_accuracy"])) * 100.0
                        for ck, cd in d.get("inband_8_80", {}).items()
                        if float(ck.rsplit("_", 1)[-1].replace("dB", "")) in CORE_SNRS and dk in cd.get("denoised", {})
                    ]
                    if vals:
                        mp[fn] = _mean(vals)
                maps[tag] = mp
            _add("DenoFlow_MC_vs_BandRouteNet_MSE", f"{dtag}|{dshort}|P1_inband", "DenoFlow_MC_ComplexSpec", "BandRouteNet_TaskBlind", maps["DF_MC_CSpec"], maps["BR_1D_MSE"])
            _add("Factorial_Loss_on_1D", f"{dtag}|{dshort}|P1_inband", "BandRouteNet_TaskBlind_ComplexSpec", "BandRouteNet_TaskBlind", maps["BR_1D_CSpec"], maps["BR_1D_MSE"])
            _add("Factorial_Spatial_under_CSpec", f"{dtag}|{dshort}|P1_inband", "DenoFlow_MC_ComplexSpec", "BandRouteNet_TaskBlind_ComplexSpec", maps["DF_MC_CSpec"], maps["BR_1D_CSpec"])

    # 2. MI paired subject-level comparisons (N=9)
    for dshort in ("EEGNetRef", "IFNet"):
        for cond_key, cond_tag in [("conditions", "P1_all4"), ("composite", "P1_composite")]:
            maps = {}
            for tag, fld in [("DF_MC_CSpec", runs_root / "phase3/cross_task_denoflow/mi_bci"), ("BR_1D_MSE", run_dir / "mi_bci"), ("BR_1D_CSpec", cspec_dir / "mi_bci")]:
                mp = {}
                for fn, d in _load_complete(fld):
                    pb = d.get("paradigms", {}).get("cross_session", {})
                    dk_use = f"frozen_clean/none/{dshort}" if f"frozen_clean/none/{dshort}" in pb.get("clean", {}) else f"frozen_clean/{dshort}"
                    vals = [
                        (float(cd["denoised"][dk_use]["balanced_accuracy"]) - float(cd["noisy"][dk_use]["balanced_accuracy"])) * 100.0
                        for cd in pb.get(cond_key, {}).values()
                        if dk_use in cd.get("denoised", {})
                    ]
                    if vals:
                        mp[fn] = _mean(vals)
                maps[tag] = mp
            _add("DenoFlow_MC_vs_BandRouteNet_MSE", f"mi_bci|{dshort}|{cond_tag}", "DenoFlow_MC_ComplexSpec", "BandRouteNet_TaskBlind", maps["DF_MC_CSpec"], maps["BR_1D_MSE"])
            _add("Factorial_Loss_on_1D", f"mi_bci|{dshort}|{cond_tag}", "BandRouteNet_TaskBlind_ComplexSpec", "BandRouteNet_TaskBlind", maps["BR_1D_CSpec"], maps["BR_1D_MSE"])
            _add("Factorial_Spatial_under_CSpec", f"mi_bci|{dshort}|{cond_tag}", "DenoFlow_MC_ComplexSpec", "BandRouteNet_TaskBlind_ComplexSpec", maps["DF_MC_CSpec"], maps["BR_1D_CSpec"])

    # 3. Sleep paired fold comparisons (N=5)
    for dtag, df_folder, br_folder, brc_folder in [
        ("sleep_edf2mass", runs_root / "phase3/cross_task_denoflow/sleep/sleepedf2mass/eval_folds", run_dir / "sleep/sleepedf2mass/eval_folds", cspec_dir / "sleep/sleepedf2mass/eval_folds"),
        ("sleep_mass2edf78", runs_root / "phase3/cross_task_denoflow/sleep/mass2sleepedf/eval_folds", run_dir / "sleep/mass2sleepedf/eval_folds", Path("__none__")),
    ]:
        for dshort in ("AttnSleep", "DeepSleepNet"):
            maps = {}
            for tag, fld in [("DF_1D_CSpec", df_folder), ("BR_1D_MSE", br_folder), ("BR_1D_CSpec", brc_folder)]:
                mp = {}
                for fn, d in _load_complete(fld):
                    dk_use = f"frozen_clean/none/{dshort}" if f"frozen_clean/none/{dshort}" in d.get("clean", {}) else f"frozen_clean/{dshort}"
                    vals = [
                        (float(cd["denoised"][dk_use]["macro_f1"]) - float(cd["noisy"][dk_use]["macro_f1"])) * 100.0
                        for cd in d.get("conditions", {}).values()
                        if dk_use in cd.get("denoised", {})
                    ]
                    if vals:
                        mp[fn] = _mean(vals)
                maps[tag] = mp
            _add("BandRouteNet_MSE_vs_DenoFlow_1D", f"{dtag}|{dshort}|P1_all4", "BandRouteNet_TaskBlind", "DenoFlow_1D_ComplexSpec", maps["BR_1D_MSE"], maps["DF_1D_CSpec"])
            if maps["BR_1D_CSpec"]:
                _add("Factorial_Loss_on_1D", f"{dtag}|{dshort}|P1_all4", "BandRouteNet_TaskBlind_ComplexSpec", "BandRouteNet_TaskBlind", maps["BR_1D_CSpec"], maps["BR_1D_MSE"])

    # 4. DEAP paired subject-level comparisons (N=20)
    for cond_key, cond_tag in [("conditions", "P1_all4"), ("composite", "P1_composite")]:
        maps = {}
        for tag, mname in [("DF_MC_CSpec", "DenoFlow_MC_ComplexSpec"), ("BR_1D_MSE", "BandRouteNet_TaskBlind")]:
            mp = {}
            for fn, d in _load_complete(run_dir / "emotion_deap" / mname):
                keys = [ak for ak in d.get("clean", {}) if ak.startswith("FC/")]
                vals = [
                    _mean([(float(cd["denoised"][ak]) - float(cd["noisy"][ak])) * 100.0 for ak in keys])
                    for cd in d.get(cond_key, {}).values()
                ]
                if vals:
                    mp[fn] = _mean(vals)
            maps[tag] = mp
        _add("BandRouteNet_MSE_vs_DenoFlow_MC", f"deap_5fold|ALL_4FAM|{cond_tag}", "BandRouteNet_TaskBlind", "DenoFlow_MC_ComplexSpec", maps["BR_1D_MSE"], maps["DF_MC_CSpec"])

    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=Path("runs/phase5_bandroutenet"))
    p.add_argument("--cspec-dir", type=Path, default=Path("runs/phase5_bandroutenet_cspec"))
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--out-dir", type=Path, default=Path("leaderboard"))
    args = p.parse_args()

    rows = (
        agg_mi(args.run_dir, args.cspec_dir, args.runs_root)
        + agg_ssvep(args.run_dir, args.cspec_dir, args.runs_root)
        + agg_sleep(args.run_dir, args.cspec_dir, args.runs_root)
        + agg_deap(args.run_dir)
    )
    _write_csv(args.out_dir / "phase5_bandroutenet_vs_denoflow_v1.csv", rows)

    paired_rows = compute_paired_stats(args.run_dir, args.cspec_dir, args.runs_root)
    _write_csv(args.out_dir / "phase5_paired_stats_v1.csv", paired_rows)

    md = ["# Phase 5: BandRouteNet (TriX-EEG #1) vs. DenoFlow-ComplexSpec & 2x2 Factorial Disentanglement\n"]
    md.append("| Task | Dataset | Paradigm | Method | Decoder | N | Clean % | Clean Δ (pp) | All-4 Gain (pp) [95% CI] | Harm % | Composite EOG+EMG (pp) | DS | FS | CNL ↓ | Clean Leak ↓ | Lat (ms) |")
    md.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        ci_str = f"[{_fmt(r['all4_ci_lo_pp'], True)}, {_fmt(r['all4_ci_hi_pp'], True)}]"
        md.append(
            f"| {r['task']} | {r['dataset']} | {r['paradigm']} | {r['method']} | {r['decoder']} | {r['n_units']} | "
            f"{_fmt(r['clean_pct'])} | {_fmt(r['clean_delta_pp'], True)} | {_fmt(r['all4_gain_pp'], True)} {ci_str} | "
            f"{_fmt(r['harm_rate_pct'], False, 1)}% | {_fmt(r['composite_gain_pp'], True)} | {_fmt(r['DS'], False, 3)} | "
            f"{_fmt(r['FS'], False, 3)} | {_fmt(r['CNL'], False, 3)} | {_fmt(r['clean_norm_leak'], False, 3)} | {_fmt(r['latency_ms'], False, 1)} |"
        )
    if paired_rows:
        md.append("\n## Paired Unit-Level Wilcoxon & Bootstrap Comparisons\n")
        md.append("| Comparison | Scenario | Method A | Method B | N | Mean A | Mean B | Paired Diff (A-B) [95% CI] | Wilcoxon p |")
        md.append("|---|---|---|---|---:|---:|---:|---:|---:|")
        for pr in paired_rows:
            md.append(
                f"| {pr['comparison']} | {pr['scenario']} | {pr['method_a']} | {pr['method_b']} | {pr['n_units']} | "
                f"{_fmt(pr['mean_a_pp'], True)} | {_fmt(pr['mean_b_pp'], True)} | "
                f"{_fmt(pr['paired_diff_pp'], True)} [{_fmt(pr['ci95_lo_pp'], True)}, {_fmt(pr['ci95_hi_pp'], True)}] | {pr['wilcoxon_p']} |"
            )
    (args.out_dir / "phase5_bandroutenet_vs_denoflow_v1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Phase 5 aggregation complete: {len(rows)} rows, {len(paired_rows)} paired tests", flush=True)


if __name__ == "__main__":
    main()
