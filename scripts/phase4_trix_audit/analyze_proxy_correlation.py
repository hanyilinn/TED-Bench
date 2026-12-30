"""Phase 4 Meta-Analysis: TriX-EEG SV/RF/BAC profiles, Proxy-vs-Downstream Spearman rho, and Fig 7.

Joins the 4-GPU TriX-EEG audit (runs/phase4_trix_audit/) with official MTB-EEG v1.0 + Phase 3
downstream decoding leaderboards to answer two central questions:
  1. Do signal/removal-faithfulness proxies (CC, dSNR, TriX DS, TriX FS, U_CNL, Task-Band CNL,
     Clean Identity, BAC) reliably predict downstream decoding rankings across ALL 4 tasks,
     3 deployment protocols (P1/P2/P3), and composite multi-artifact stress tests?
  2. How do v1.0 single-channel oracle models vs. classical spatial ASR vs. our Phase-3 blind
     DenoFlow-ComplexSpec separate on Artifact Gain Error (AGE), Band-Wise Conditional Neural
     Leakage (CNL_band), Clean Norm Leakage, and Black-Box Spectral Sensitivity (BAC)?
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as h:
        return list(csv.DictReader(h))


def _mean(vals: List[float]) -> float:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    return float(arr.mean()) if arr.size else float("nan")


def load_trix_profiles(audit_dir: Path) -> Tuple[List[Dict[str, object]], Dict[Tuple[str, str, str], Dict[str, float]]]:
    """Aggregate all 4-GPU TriX audit JSONs into model-level profiles per (dataset, regime, model)."""
    # buckets[(dataset, regime, model)][metric] -> list[float]
    buckets: Dict[Tuple[str, str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    bac_buckets: Dict[Tuple[str, str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    dir_specs = [
        ("mi_bci", audit_dir / "mi_bci", "conditions"),
        ("ssvep_bench", audit_dir / "ssvep_bench", "broadband"),
        ("ssvep_bench_inband", audit_dir / "ssvep_bench", "inband_8_80"),
        ("sleep_mass_ss3", audit_dir / "sleep_mass_ss3", "conditions"),
        ("sleep_sleepedf78", audit_dir / "sleep_sleepedf78", "conditions"),
        ("emotion_deap", audit_dir / "emotion_deap", "conditions"),
    ]

    for ds_tag, folder, cond_key in dir_specs:
        if not folder.is_dir():
            continue
        for jf in sorted(folder.glob("*.json")):
            d = json.loads(jf.read_text(encoding="utf-8"))
            if d.get("status") != "complete":
                continue

            # 1. Clean identity
            ci_key = "clean_identity_inband" if ds_tag == "ssvep_bench_inband" else "clean_identity"
            for mname, metrics in d.get(ci_key, {}).items():
                for mk, mv in metrics.items():
                    buckets[(ds_tag, "clean_input", mname)][mk].append(float(mv))

            # 2. Artifacts x Core-3-SNR
            for ck, mdict in d.get(cond_key, {}).items():
                art = ck.rsplit("_", 1)[0]
                for mname, metrics in mdict.items():
                    for mk, mv in metrics.items():
                        buckets[(ds_tag, "all4", mname)][mk].append(float(mv))
                        buckets[(ds_tag, art, mname)][mk].append(float(mv))

            # 3. Composite EOG+EMG
            for ck, mdict in d.get("composite", {}).items():
                for mname, metrics in mdict.items():
                    for mk, mv in metrics.items():
                        buckets[(ds_tag, "composite", mname)][mk].append(float(mv))

            # 4. Black-box BAC
            if ds_tag != "ssvep_bench_inband":
                for art, mdict in d.get("bac", {}).items():
                    for mname, metrics in mdict.items():
                        for mk, mv in metrics.items():
                            bac_buckets[(ds_tag, "all4", mname)][mk].append(float(mv))
                            bac_buckets[(ds_tag, art, mname)][mk].append(float(mv))

    summary_map: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    rows: List[Dict[str, object]] = []
    all_keys = sorted(set(buckets.keys()) | set(bac_buckets.keys()))
    for key in all_keys:
        ds_tag, regime, mname = key
        m_avg = {mk: round(_mean(vals), 5) for mk, vals in buckets.get(key, {}).items()}
        b_avg = {mk: round(_mean(vals), 5) for mk, vals in bac_buckets.get(key, {}).items()}
        merged = {**m_avg, **b_avg}
        # Attach clean_input_leakage onto all4/artifact rows for unified proxy testing
        ci_vals = buckets.get((ds_tag, "clean_input", mname), {})
        if ci_vals and regime != "clean_input":
            merged["clean_input_norm_leakage"] = round(_mean(ci_vals.get("clean_norm_leakage", [])), 5)
            merged["clean_input_U_CNL"] = round(_mean(ci_vals.get("U_CNL", [])), 5)
            merged["clean_input_identity_utility"] = round(1.0 - min(1.0, max(0.0, _mean(ci_vals.get("clean_norm_leakage", [])))), 5)
        summary_map[key] = merged
        rows.append({"dataset": ds_tag, "regime": regime, "model": mname, **merged})

    return rows, summary_map


def load_mi_per_artifact_downstream(legacy_root: Path, phase2_dir: Path) -> Dict[Tuple[str, str], float]:
    """Extract exact MI BCIC-IV-2a cross_session P1 per-artifact (EOG / EMG) plugin gain across all 15 models."""
    # Deduplicated by (art, model, subj, snr, dec) -> plugin_gain
    cells: Dict[Tuple[str, str, str, float, str], float] = {}
    subjects = [f"A{i:02d}" for i in range(1, 10)]
    core_snrs = (-5.0, 0.0, 5.0)

    # 1. Canonical R3 standard_cells.csv (-5, 0 dB for core 5 neural + WaveletBayes)
    r3_csv = legacy_root / "experiments" / "benchmark_snr_m7_p2_20261105" / "corrected_report_r3_20261110" / "standard_cells.csv"
    if r3_csv.is_file():
        for row in _read_csv(r3_csv):
            if (
                row["task"] == "mi"
                and row["dataset"] == "mi_bci"
                and row["paradigm"] == "cross_session"
                and row["protocol"] == "frozen_clean"
                and row["artifact"] in ("EOG", "EMG")
                and round(float(row["snr_db"]), 1) in (-5.0, 0.0, 5.0)
                and row["model"] != "ICA_ICLabel"
            ):
                cells[(row["artifact"], row["model"], row["split"], round(float(row["snr_db"]), 1), row["decoder"])] = float(row["plugin_gain"])

    for subj in subjects:
        # 2. Legacy 2-model + 5-model manifests (covers -5, 0, +5 dB for core 5 neural)
        for root_name in ("results_mi_v2_artifact_eval", "results_mi_v2_artifact_eval_5den"):
            leg_p = legacy_root / root_name / "mi_bci" / "cross_session" / subj / "manifest.json"
            if not leg_p.is_file():
                continue
            leg = json.loads(leg_p.read_text(encoding="utf-8"))
            for art in ("EOG", "EMG"):
                for snr in core_snrs:
                    c = leg.get("conditions", {}).get(f"{art}_{snr:.1f}dB")
                    if not c:
                        continue
                    for dec in ("EEGNetRef", "IFNet"):
                        if dec not in c.get("noisy", {}):
                            continue
                        base_ba = float(c["noisy"][dec]["frozen_clean"]["balanced_accuracy"])
                        cells.setdefault((art, "Identity", subj, snr, dec), 0.0)
                        for mname, md in c.get("denoisers", {}).items():
                            if dec in md.get("classifiers", {}) and "frozen_clean" in md["classifiers"][dec]:
                                den_ba = float(md["classifiers"][dec]["frozen_clean"]["balanced_accuracy"])
                                cells[(art, mname, subj, snr, dec)] = den_ba - base_ba

        # 3. Phase 2 extended neural + BandpassNotch + ASR (note: under shards/)
        for p2_p in (
            phase2_dir / "mi_extended" / "shards" / "mi_bci" / "cross_session" / f"{subj}.json",
            phase2_dir / "wavelet_plus5" / "mi" / "shards" / "mi_bci" / "cross_session" / f"{subj}.json",
        ):
            if not p2_p.is_file():
                continue
            p2 = json.loads(p2_p.read_text(encoding="utf-8"))
            for art in ("EOG", "EMG"):
                for snr in core_snrs:
                    c = p2.get("conditions", {}).get(f"{art}_{snr:.1f}dB")
                    if not c:
                        continue
                    for dk in ("frozen_clean/none/EEGNetRef", "frozen_clean/none/IFNet"):
                        if dk not in c.get("noisy", {}):
                            continue
                        dec = dk.rsplit("/", 1)[-1]
                        base_ba = float(c["noisy"][dk]["balanced_accuracy"])
                        for mname, md in c.get("methods", {}).items():
                            if mname == "ICA_ICLabel":
                                continue
                            if dk in md.get("metrics", {}):
                                cells[(art, mname, subj, snr, dec)] = float(md["metrics"][dk]["balanced_accuracy"]) - base_ba

        # 4. Phase 3 LOSO DenoFlow_MC_ComplexSpec
        df_p = Path("runs/phase3/cross_task_denoflow/mi_bci") / f"{subj}.json"
        if df_p.is_file():
            df = json.loads(df_p.read_text(encoding="utf-8"))
            cs = df.get("paradigms", {}).get("cross_session", {})
            for art in ("EOG", "EMG"):
                for snr in core_snrs:
                    c = cs.get("conditions", {}).get(f"{art}_{snr:.1f}dB")
                    if not c:
                        continue
                    for dk in ("frozen_clean/none/EEGNetRef", "frozen_clean/none/IFNet"):
                        if dk in c.get("noisy", {}) and dk in c.get("denoised", {}):
                            dec = dk.rsplit("/", 1)[-1]
                            cells[(art, "DenoFlow_MC_ComplexSpec", subj, snr, dec)] = (
                                float(c["denoised"][dk]["balanced_accuracy"]) - float(c["noisy"][dk]["balanced_accuracy"])
                            )

    buckets: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for (art, mname, _subj, _snr, _dec), gain in cells.items():
        buckets[(art, mname)].append(gain)
    return {k: float(np.mean(v)) * 100.0 for k, v in buckets.items() if v}


def compute_proxy_correlations(
    trix_map: Dict[Tuple[str, str, str], Dict[str, float]],
    leaderboard_dir: Path,
    legacy_root: Path,
    phase2_dir: Path,
) -> List[Dict[str, object]]:
    """Compute Spearman rho between TriX/Signal proxies and actual downstream plugin gain across 9 regimes."""
    v1_core = _read_csv(leaderboard_dir / "core3snr_results_v1.csv")
    v1_stress = _read_csv(leaderboard_dir / "stress_test_results_v1.csv")
    p3_ssvep = _read_csv(leaderboard_dir / "ssvep_denoflow_ablation_v1.csv")
    p3_ct = _read_csv(leaderboard_dir / "denoflow_cross_task_v1.csv")
    mi_art_ds = load_mi_per_artifact_downstream(legacy_root, phase2_dir)

    # Helper to build {model: downstream_gain_pp} per scenario
    def _v1_gain_map(task: str, ds: str, par: str, prot: str, dec_filter=None, iface_filter=None) -> Dict[str, float]:
        tmp: Dict[str, List[float]] = defaultdict(list)
        for r in v1_core:
            if r["task"] != task or r["dataset"] != ds or r["paradigm"] != par or r["protocol"] != prot:
                continue
            if dec_filter and r["decoder"] not in dec_filter:
                continue
            if iface_filter and r["interface"] != iface_filter:
                continue
            if r["model"] == "ICA_ICLabel":
                continue
            tmp[r["model"]].append(float(r["plugin_gain"]) * 100.0)
        return {m: float(np.mean(v)) for m, v in tmp.items()}

    # Add Phase-3 DenoFlow into MI, Sleep, SSVEP downstream maps
    mi_p1 = _v1_gain_map("mi", "mi_bci", "cross_session", "frozen_clean")
    mi_p2 = _v1_gain_map("mi", "mi_bci", "cross_session", "noise_augmented")
    mi_p3 = _v1_gain_map("mi", "mi_bci", "cross_session", "denoiser_aware")
    for r in p3_ct:
        if r["task"] == "mi" and r["paradigm"] == "cross_session" and r["condition_group"] == "standard_4art":
            if r["decoder"].startswith("frozen_clean/"):
                mi_p1.setdefault("DenoFlow_MC_ComplexSpec_list", [])
                mi_p1["DenoFlow_MC_ComplexSpec_list"].append(float(r["delta_vs_noisy_pp"]))
            elif r["decoder"].startswith("noise_augmented/"):
                mi_p2.setdefault("DenoFlow_MC_ComplexSpec_list", [])
                mi_p2["DenoFlow_MC_ComplexSpec_list"].append(float(r["delta_vs_noisy_pp"]))
    if "DenoFlow_MC_ComplexSpec_list" in mi_p1:
        mi_p1["DenoFlow_MC_ComplexSpec"] = float(np.mean(mi_p1.pop("DenoFlow_MC_ComplexSpec_list")))
    if "DenoFlow_MC_ComplexSpec_list" in mi_p2:
        mi_p2["DenoFlow_MC_ComplexSpec"] = float(np.mean(mi_p2.pop("DenoFlow_MC_ComplexSpec_list")))

    mi_eog_p1 = {m: v for (a, m), v in mi_art_ds.items() if a == "EOG"}
    mi_emg_p1 = {m: v for (a, m), v in mi_art_ds.items() if a == "EMG"}

    emotion_p1 = _v1_gain_map("emotion", "DEAP", "subject_dependent_trial_cv", "frozen_clean")
    emotion_p2 = _v1_gain_map("emotion", "DEAP", "subject_dependent_trial_cv", "noise_augmented")
    emotion_p3 = _v1_gain_map("emotion", "DEAP", "subject_dependent_trial_cv", "denoiser_aware")

    sleep_mass_p1 = _v1_gain_map("sleep", "mass_ss3", "subject_wise", "frozen_clean", iface_filter="generic")
    sleep_edf_p1 = _v1_gain_map("sleep", "sleepedf78", "subject_wise", "frozen_clean", iface_filter="generic")
    for r in p3_ct:
        if r["task"] == "sleep" and r["condition_group"] == "standard_4art" and r["decoder"].startswith("frozen_clean/"):
            target = sleep_mass_p1 if r["dataset"] == "mass_ss3" else sleep_edf_p1
            target.setdefault("DenoFlow_list", []).append(float(r["delta_vs_noisy_pp"]))
    for target in (sleep_mass_p1, sleep_edf_p1):
        if "DenoFlow_list" in target:
            target["DenoFlow_1D_ComplexSpec"] = float(np.mean(target.pop("DenoFlow_list")))

    ssvep_fbcca_p1 = _v1_gain_map("ssvep", "ssvep_bench", "cross_block", "frozen_clean", dec_filter={"FBCCA"})
    ssvep_deep_p1 = _v1_gain_map("ssvep", "ssvep_bench", "cross_block", "frozen_clean", dec_filter={"CNNFormer", "SSVEPformer"})
    for r in p3_ssvep:
        if r["eval_dataset"] == "ssvep_bench" and r["protocol_group"] == "cross_dataset_zero_shot" and r["snr_mode"] == "broadband" and r["artifact_group"] == "all4":
            if r["decoder"] == "frozen_clean/none/FBCCA":
                ssvep_fbcca_p1[r["method"]] = float(r["delta_vs_noisy_pp"])
            elif r["decoder"] in ("frozen_clean/none/CNNFormer", "frozen_clean/none/SSVEPformer"):
                ssvep_deep_p1.setdefault(f"{r['method']}_l", []).append(float(r["delta_vs_noisy_pp"]))
    for k in list(ssvep_deep_p1.keys()):
        if k.endswith("_l"):
            ssvep_deep_p1[k[:-2]] = float(np.mean(ssvep_deep_p1.pop(k)))

    # Composite EOG+EMG downstream maps on MI and Emotion (stress_test_results_v1.csv uses 'method' and '@ckpt_')
    def _stress_comp_map(task: str, ds: str, par: str, prot: str = "frozen_clean") -> Dict[str, float]:
        comp_tmp: Dict[str, List[float]] = defaultdict(list)
        for r in v1_stress:
            if (
                r["task"] == task
                and r["dataset"] == ds
                and r["paradigm"] == par
                and r["scenario"] == "composite_EOG_EMG"
                and r["protocol"] == prot
            ):
                m = r["method"]
                if "_then_" in m:
                    continue
                if m in ("Identity", "BandpassNotch", "WaveletBayes", "ASR"):
                    comp_tmp[m].append(float(r["plugin_gain"]) * 100.0)
                elif "@ckpt_EOG" in m or "@ckpt_EMG" in m:
                    comp_tmp[m.replace("@ckpt_", "_ckpt")].append(float(r["plugin_gain"]) * 100.0)
                elif m.endswith("_ckptEOG") or m.endswith("_ckptEMG"):
                    comp_tmp[m].append(float(r["plugin_gain"]) * 100.0)
        return {m: float(np.mean(vals)) for m, vals in comp_tmp.items()}

    mi_comp_p1 = _stress_comp_map("mi", "mi_bci", "cross_session", "frozen_clean")
    df_mi_comp = [float(r["delta_vs_noisy_pp"]) for r in p3_ct if r["task"] == "mi" and r["paradigm"] == "cross_session" and r["condition_group"] == "composite_EOG+EMG" and r["decoder"].startswith("frozen_clean/")]
    if df_mi_comp:
        mi_comp_p1["DenoFlow_MC_ComplexSpec"] = float(np.mean(df_mi_comp))
    emotion_comp_p1 = _stress_comp_map("emotion", "DEAP", "subject_dependent_trial_cv", "frozen_clean")

    scenarios = [
        ("MI_EOG_P1 (TriX Rep.)", "mi_bci", "EOG", mi_eog_p1, "CNL_alpha"),
        ("MI_EMG_P1", "mi_bci", "EMG", mi_emg_p1, "CNL_beta"),
        ("MI_All4_P1", "mi_bci", "all4", mi_p1, "CNL_beta"),
        ("MI_All4_P2 (NoiseAug)", "mi_bci", "all4", mi_p2, "CNL_beta"),
        ("MI_All4_P3 (DenAware)", "mi_bci", "all4", mi_p3, "CNL_beta"),
        ("MI_Composite_P1", "mi_bci", "composite", mi_comp_p1, "CNL_beta"),
        ("Emotion_DEAP_P1", "emotion_deap", "all4", emotion_p1, "CNL_beta"),
        ("Emotion_DEAP_P2 (NoiseAug)", "emotion_deap", "all4", emotion_p2, "CNL_beta"),
        ("Emotion_DEAP_P3 (DenAware)", "emotion_deap", "all4", emotion_p3, "CNL_beta"),
        ("Emotion_Composite_P1", "emotion_deap", "composite", emotion_comp_p1, "CNL_beta"),
        ("Sleep_MASS_P1 (Gen.)", "sleep_mass_ss3", "all4", sleep_mass_p1, "CNL_delta"),
        ("Sleep_EDF_P1 (Gen.)", "sleep_sleepedf78", "all4", sleep_edf_p1, "CNL_delta"),
        ("SSVEP_FBCCA_P1", "ssvep_bench", "all4", ssvep_fbcca_p1, "CNL_h3_32_48"),
        ("SSVEP_Deep_P1", "ssvep_bench", "all4", ssvep_deep_p1, "CNL_h3_32_48"),
    ]

    proxies = [
        ("CC", "CC_sv", 1.0),
        ("dSNR", "delta_SNR_trace", 1.0),
        ("BPS", "BPS", 1.0),
        ("TriX_DS", "DS", 1.0),
        ("TriX_FS", "FS", 1.0),
        ("U_AGE", "U_AGE", 1.0),
        ("U_CNL", "U_CNL", 1.0),
        ("TaskBand_U_CNL", "__TASK_BAND_CNL__", -1.0),  # lower CNL_band => higher utility
        ("Clean_Identity", "clean_input_identity_utility", 1.0),
        ("BAC_Corrected", "BAC", 1.0),
        ("BAC_TriX_Eq31", "BAC_trix_eq31", 1.0),
    ]

    corr_rows: List[Dict[str, object]] = []
    for sc_name, ds_tag, regime, ds_map, task_cnl_key in scenarios:
        for proxy_label, metric_key, sign in proxies:
            xs, ys, matched_models = [], [], []
            for mname, y_val in sorted(ds_map.items()):
                if mname == "Identity":
                    # Exclude Identity from FS/BAC correlations because a_hat=0 is degenerate (matching TriX-EEG!)
                    continue
                trix_d = trix_map.get((ds_tag, regime, mname), {})
                actual_key = task_cnl_key if metric_key == "__TASK_BAND_CNL__" else metric_key
                x_val = trix_d.get(actual_key)
                if x_val is not None and np.isfinite(x_val) and np.isfinite(y_val):
                    xs.append(sign * float(x_val))
                    ys.append(float(y_val))
                    matched_models.append(mname)
            if len(xs) >= 5:
                rho, pval = spearmanr(xs, ys)
            else:
                rho, pval = float("nan"), float("nan")
            corr_rows.append(
                {
                    "scenario": sc_name,
                    "dataset": ds_tag,
                    "regime": regime,
                    "proxy": proxy_label,
                    "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else float("nan"),
                    "p_value": round(float(pval), 5) if np.isfinite(pval) else float("nan"),
                    "n_models": len(xs),
                    "models": ";".join(matched_models),
                }
            )
    return corr_rows


def plot_fig7(
    corr_rows: List[Dict[str, object]],
    trix_map: Dict[Tuple[str, str, str], Dict[str, float]],
    sanity: Dict[str, object],
    out_dir: Path,
) -> None:
    """Generate 3-panel IEEE Figure 7: Proxy-Failure Heatmap + Band-CNL Cure + BAC Adaptation."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.4,
        "axes.labelsize": 8.3,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0, 1.08]})

    # ------------------------------------------------------------------
    # Panel A: Spearman rho Heatmap (Proxies x Downstream Scenarios)
    # ------------------------------------------------------------------
    ax = axes[0]
    proxy_order = [
        ("CC", "CC"),
        ("dSNR", "ΔSNR"),
        ("TriX_DS", "TriX DS (L1)"),
        ("TriX_FS", "TriX FS (L2)"),
        ("U_CNL", "U_CNL (Broad)"),
        ("TaskBand_U_CNL", "Task-Band CNL"),
        ("Clean_Identity", "Clean Identity"),
        ("BAC_Corrected", "BAC (Corrected)"),
        ("BAC_TriX_Eq31", "BAC (TriX Eq.31)"),
    ]
    sc_order = [
        ("MI_EOG_P1 (TriX Rep.)", "MI\nEOG P1"),
        ("MI_All4_P1", "MI\nAll4 P1"),
        ("MI_All4_P2 (NoiseAug)", "MI\nAll4 P2"),
        ("MI_All4_P3 (DenAware)", "MI\nAll4 P3"),
        ("MI_Composite_P1", "MI\nComp P1"),
        ("Emotion_DEAP_P1", "Emotion\nDEAP P1"),
        ("Sleep_MASS_P1 (Gen.)", "Sleep\nMASS P1"),
        ("Sleep_EDF_P1 (Gen.)", "Sleep\nEDF P1"),
        ("SSVEP_FBCCA_P1", "SSVEP\nFBCCA"),
        ("SSVEP_Deep_P1", "SSVEP\nDeep P1"),
    ]
    c_idx = {(r["proxy"], r["scenario"]): (r["spearman_rho"], r["p_value"]) for r in corr_rows}
    mat = np.full((len(proxy_order), len(sc_order)), np.nan)
    pmat = np.full((len(proxy_order), len(sc_order)), np.nan)
    for i, (pk, _) in enumerate(proxy_order):
        for j, (sk, _) in enumerate(sc_order):
            val = c_idx.get((pk, sk))
            if val is not None:
                mat[i, j], pmat[i, j] = val

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#efefef")
    im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(sc_order)))
    ax.set_xticklabels([s[1] for s in sc_order], fontsize=6.6)
    ax.set_yticks(np.arange(len(proxy_order)))
    ax.set_yticklabels([p[1] for p in proxy_order], fontsize=7.4)
    ax.set_xticks(np.arange(-0.5, len(sc_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(proxy_order), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                star = "*" if (np.isfinite(pmat[i, j]) and pmat[i, j] < 0.05) else ""
                color = "white" if abs(v) > 0.58 else "#111111"
                ax.text(j, i, f"{v:+.2f}{star}", ha="center", va="center", fontsize=6.2, color=color, fontweight="bold" if star else "normal")
            else:
                ax.text(j, i, "—", ha="center", va="center", fontsize=7.0, color="#888888")
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label(r"Spearman $\rho$ vs. Downstream Gain", fontsize=7.5)
    ax.set_title(r"(a) Where Signal / TriX Proxies Succeed vs. Fail ($\rho$, *p<0.05)")

    # ------------------------------------------------------------------
    # Panel B: Band-Wise Conditional Neural Leakage (CNL_band) on SSVEP In-Band
    # ------------------------------------------------------------------
    ax = axes[1]
    bands = [
        ("CNL_f0_8_16", r"$f_0$ (8-16)"),
        ("CNL_h2_16_32", r"$2f_0$ (16-32)"),
        ("CNL_h3_32_48", r"$3f_0$ (32-48)"),
        ("CNL_h4_48_80", r"$4f_0$ (48-80)"),
    ]
    models_b = [
        ("EEGDnet", "v1.0 EEGDnet (1D)", "#d62728"),
        ("CT_DCENet", "v1.0 CT_DCENet (1D)", "#ff7f0e"),
        ("ASR", "ASR (Spatial)", "#2ca02c"),
        ("V1_SingleCh_PB_MSE", "V1: 1D Adapted", "#9467bd"),
        ("V3_DenoFlow_MC_ComplexSpec", "V3: DenoFlow-MC (0-lbl)", "#1f77b4"),
    ]
    bx = np.arange(len(bands))
    bw = 0.155
    for idx_m, (mkey, mlabel, col) in enumerate(models_b):
        d = trix_map.get(("ssvep_bench_inband", "all4", mkey), {})
        vals = [d.get(bk, float("nan")) for bk, _ in bands]
        ax.bar(bx + (idx_m - 2) * bw, vals, width=bw, label=mlabel, color=col, alpha=0.92)
    ax.set_xticks(bx)
    ax.set_xticklabels([b[1] for b in bands], fontsize=7.2)
    ax.set_ylabel("Conditional Neural Leakage (CNL ↓, Lower=Better)")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("(b) SSVEP Harmonic Neural Theft (Band-Wise CNL)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Black-Box BAC (Corrected vs TriX Eq.31) — Anchor Proof + MI Benchmark
    # ------------------------------------------------------------------
    ax = axes[2]
    sfp = sanity.get("bac_sign_flip_proof", {})
    entries_c = [
        ("Identity\n(Anchor)", sfp.get("Identity", {}).get("BAC", 0.0), float("nan"), sfp.get("Identity", {}).get("BAC_trix_eq31", float("nan"))),
        ("HP 4Hz\n(Ideal EOG)", sfp.get("Highpass4Hz_IdealEOGBand", {}).get("BAC", float("nan")), float("nan"), sfp.get("Highpass4Hz_IdealEOGBand", {}).get("BAC_trix_eq31", float("nan"))),
        ("Bandpass", trix_map.get(("mi_bci", "EOG", "BandpassNotch"), {}).get("BAC", float("nan")), trix_map.get(("mi_bci", "EMG", "BandpassNotch"), {}).get("BAC", float("nan")), trix_map.get(("mi_bci", "EOG", "BandpassNotch"), {}).get("BAC_trix_eq31", float("nan"))),
        ("ASR", trix_map.get(("mi_bci", "EOG", "ASR"), {}).get("BAC", float("nan")), trix_map.get(("mi_bci", "EMG", "ASR"), {}).get("BAC", float("nan")), trix_map.get(("mi_bci", "EOG", "ASR"), {}).get("BAC_trix_eq31", float("nan"))),
        ("EEGDnet\n(Oracle)", trix_map.get(("mi_bci", "EOG", "EEGDnet"), {}).get("BAC", float("nan")), trix_map.get(("mi_bci", "EMG", "EEGDnet"), {}).get("BAC", float("nan")), trix_map.get(("mi_bci", "EOG", "EEGDnet"), {}).get("BAC_trix_eq31", float("nan"))),
        ("CT_DCENet\n(Oracle)", trix_map.get(("mi_bci", "EOG", "CT_DCENet"), {}).get("BAC", float("nan")), trix_map.get(("mi_bci", "EMG", "CT_DCENet"), {}).get("BAC", float("nan")), trix_map.get(("mi_bci", "EOG", "CT_DCENet"), {}).get("BAC_trix_eq31", float("nan"))),
        ("DenoFlow\n(Blind MC)", trix_map.get(("mi_bci", "EOG", "DenoFlow_MC_ComplexSpec"), {}).get("BAC", float("nan")), trix_map.get(("mi_bci", "EMG", "DenoFlow_MC_ComplexSpec"), {}).get("BAC", float("nan")), trix_map.get(("mi_bci", "EOG", "DenoFlow_MC_ComplexSpec"), {}).get("BAC_trix_eq31", float("nan"))),
    ]
    cx = np.arange(len(entries_c))
    cw = 0.25
    eog_corr = [e[1] for e in entries_c]
    emg_corr = [e[2] for e in entries_c]
    eog_eq31 = [e[3] for e in entries_c]

    ax.bar(cx - cw, eog_corr, width=cw, label="Corrected BAC (EOG)", color="#1f77b4", alpha=0.92)
    ax.bar(cx, emg_corr, width=cw, label="Corrected BAC (EMG)", color="#2ca02c", alpha=0.92)
    ax.bar(cx + cw, eog_eq31, width=cw, label="TriX Eq.31 BAC (EOG, Sign-Flip)", color="#d62728", alpha=0.80)
    ax.axvline(1.5, color="#555555", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.text(0.5, 0.96, "Sanity Anchors", ha="center", va="top", fontsize=6.5, color="#444444", style="italic")
    ax.text(4.1, 0.96, "MI Benchmark (N=9)", ha="center", va="top", fontsize=6.5, color="#444444", style="italic")
    ax.set_xticks(cx)
    ax.set_xticklabels([e[0] for e in entries_c], fontsize=6.4)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Band Artifact Consistency (BAC ↑)")
    ax.set_title("(c) Black-Box BAC: Corrected vs. TriX Eq. 31 (MI)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.90), frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        f = out_dir / f"fig7_trix_proxy_failure_and_cnl.{ext}"
        fig.savefig(f, bbox_inches="tight")
        print(f"Saved {f}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-dir", type=Path, default=Path("runs/phase4_trix_audit"))
    p.add_argument("--leaderboard-dir", type=Path, default=Path("leaderboard"))
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--phase2-dir", type=Path, default=Path("runs/phase2"))
    args = p.parse_args()

    prof_rows, trix_map = load_trix_profiles(args.audit_dir)
    corr_rows = compute_proxy_correlations(trix_map, args.leaderboard_dir, args.legacy_root, args.phase2_dir)

    _write_csv(args.leaderboard_dir / "trix_rf_bac_profiles_v1.csv", prof_rows)
    _write_csv(args.leaderboard_dir / "proxy_vs_downstream_spearman_v1.csv", corr_rows)

    # Sanity-check CSV
    sanity_path = args.audit_dir / "sanity_checks.json"
    sanity_dict: Dict[str, object] = {}
    sanity_rows: List[Dict[str, object]] = []
    if sanity_path.is_file():
        s = json.loads(sanity_path.read_text(encoding="utf-8"))
        sanity_dict = s
        for art, md in s.get("untrained_vs_trained", {}).items():
            for mname, vals in md.items():
                sanity_rows.append({"check": "untrained_vs_trained", "artifact": art, "variant": mname, **{k: round(float(v), 5) for k, v in vals.items() if k in ("DS", "FS", "AGE", "CNL", "U_CNL", "BAC", "BAC_trix_eq31")}})
        for art, md in s.get("wrong_artifact_check", {}).items():
            for mname, vals in md.items():
                sanity_rows.append({"check": "wrong_artifact_rms_matched", "artifact": art, "variant": mname, **{k: round(float(v), 5) for k, v in vals.items() if k in ("RAS", "RAER", "U_RAER", "U_ARE", "AGE", "U_AGE", "CNL", "U_CNL", "FS")}})
        for mname, vals in s.get("bac_sign_flip_proof", {}).items():
            sanity_rows.append({"check": "bac_sign_flip_proof", "artifact": "EOG", "variant": mname, **{k: round(float(v), 5) for k, v in vals.items() if k in ("BAC", "BAC_trix_eq31", "BAC_art_q_delta", "BAC_rem_p_delta", "BAC_out_p_delta")}})
        _write_csv(args.leaderboard_dir / "sanity_checks_v1.csv", sanity_rows)

    # Concise Markdown summary
    md = ["# MTB-EEG Phase 4: TriX-EEG Removal Faithfulness, Black-Box BAC & Cross-Task Proxy Audit\n"]
    md.append("## 1. Spearman Rank Correlation (Signal / TriX Proxies vs. Actual Downstream Plugin Gain)\n")
    md.append("| Scenario | CC | ΔSNR | TriX DS | TriX FS | U_CNL | Task-Band CNL | Clean Identity | BAC (Corr.) | BAC (Eq.31) | N |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    by_sc = defaultdict(dict)
    n_sc = {}
    for r in corr_rows:
        by_sc[r["scenario"]][r["proxy"]] = r["spearman_rho"]
        if r["proxy"] == "TriX_DS":
            n_sc[r["scenario"]] = r["n_models"]
    for sc in dict.fromkeys(r["scenario"] for r in corr_rows):
        d = by_sc[sc]
        def _fmt(k):
            v = d.get(k, float("nan"))
            return f"{v:+.3f}" if np.isfinite(v) else "—"
        md.append(f"| {sc} | {_fmt('CC')} | {_fmt('dSNR')} | {_fmt('TriX_DS')} | {_fmt('TriX_FS')} | {_fmt('U_CNL')} | {_fmt('TaskBand_U_CNL')} | {_fmt('Clean_Identity')} | {_fmt('BAC_Corrected')} | {_fmt('BAC_TriX_Eq31')} | {n_sc.get(sc, 0)} |")

    md.append("\n## 2. Removal Faithfulness (AGE / CNL / Clean Norm Leakage) — v1.0 Oracle vs. Phase-3 Blind DenoFlow\n")
    md.append("| Dataset | Model | DS | FS | AGE ↓ | CNL ↓ | Clean Norm Leak ↓ | BAC ↑ | BAC_Eq31 |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    highlights = [
        ("mi_bci", "all4", ["ASR", "BandpassNotch", "EEGDnet", "ResCNN", "CT_DCENet", "DenoFlow_MC_ComplexSpec"]),
        ("ssvep_bench_inband", "all4", ["ASR", "EEGDnet", "CT_DCENet", "V1_SingleCh_PB_MSE", "V3_DenoFlow_MC_ComplexSpec", "V4_DenoFlow_MC_CLS"]),
        ("sleep_mass_ss3", "all4", ["BandpassNotch", "EEGDnet", "EEGDnet_res0.5", "ResCNN", "DenoFlow_1D_ComplexSpec"]),
        ("emotion_deap", "all4", ["BandpassNotch", "ASR", "EEGDnet", "ResCNN", "CT_DCENet"]),
    ]
    for ds_tag, reg, mlist in highlights:
        bac_ds = "ssvep_bench" if ds_tag == "ssvep_bench_inband" else ds_tag
        for m in mlist:
            v = trix_map.get((ds_tag, reg, m), {})
            vb = trix_map.get((bac_ds, reg, m), {})
            if not v:
                continue
            def _f2(d, k):
                x = d.get(k, float("nan"))
                return f"{x:.3f}" if np.isfinite(x) else "—"
            md.append(f"| {ds_tag} | {m} | {_f2(v,'DS')} | {_f2(v,'FS')} | {_f2(v,'AGE')} | {_f2(v,'CNL')} | {_f2(v,'clean_input_norm_leakage')} | {_f2(vb,'BAC')} | {_f2(vb,'BAC_trix_eq31')} |")

    (args.leaderboard_dir / "phase4_trix_audit_v1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    plot_fig7(corr_rows, trix_map, sanity_dict, args.leaderboard_dir / "paper_assets")
    print(f"Phase 4 meta-analysis complete: profiles={len(prof_rows)}, corr={len(corr_rows)}, sanity={len(sanity_rows)}", flush=True)


if __name__ == "__main__":
    main()
