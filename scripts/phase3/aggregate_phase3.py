"""Aggregate all Phase 3 experiments (Batches 3.1-3.4) into CSV tables, Markdown, LaTeX, and Fig 6."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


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


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std(ddof=1) if arr.size > 1 else 0.0)


def aggregate_batch31(base_dir: Path) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Aggregate Batch 3.1 (SSVEP interface audit: passband, blend, broadband vs in-band SNR, harmonics)."""
    perf_buckets: Dict[Tuple[str, str, str, str, str], List[float]] = defaultdict(list)
    clean_buckets: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
    cp_buckets: Dict[Tuple[str, str, str, str], List[float]] = defaultdict(list)
    harm_buckets: Dict[Tuple[str, str, str, str], List[float]] = defaultdict(list)

    for ds_dir in sorted(base_dir.iterdir()):
        if not ds_dir.is_dir():
            continue
        ds = ds_dir.name
        for jf in sorted(ds_dir.glob("*.json")):
            d = json.loads(jf.read_text(encoding="utf-8"))
            if d.get("status") != "complete":
                continue
            for dec_key, m in d.get("clean", {}).items():
                clean_buckets[(ds, dec_key, "clean")].append(float(m["balanced_accuracy"]))

            for cp_key, entry in d.get("clean_preservation", {}).items():
                method = cp_key.split("/")[0]
                for dec_key, m in entry.get("metrics", {}).items():
                    cp_buckets[(ds, method, dec_key, "cp")].append(float(m["balanced_accuracy"]))
                for hk, hv in entry.get("harmonics", {}).items():
                    harm_buckets[(ds, "clean", method, hk)].append(float(hv))

            for mode in ("broadband", "inband_8_80"):
                for ck, methods_dict in d.get(mode, {}).items():
                    art, snr_s = ck.rsplit("_", 1)
                    snr_tag = snr_s.replace("dB", "")
                    id_metrics = methods_dict.get("Identity", {}).get("metrics", {})
                    for method, m_entry in methods_dict.items():
                        for dec_key, m in m_entry.get("metrics", {}).items():
                            ba = float(m["balanced_accuracy"])
                            perf_buckets[(ds, mode, art, snr_tag, f"{method}|{dec_key}")].append(ba)
                            if dec_key in id_metrics:
                                delta = ba - float(id_metrics[dec_key]["balanced_accuracy"])
                                perf_buckets[(ds, mode, art, snr_tag, f"{method}|{dec_key}|delta")].append(delta)
                        if "harmonics" in m_entry and art == "EMG" and snr_tag == "-5.0":
                            for hk, hv in m_entry["harmonics"].items():
                                harm_buckets[(ds, f"{mode}_EMG_-5dB", method, hk)].append(float(hv))

    rows: List[Dict[str, object]] = []
    # Summarize across artifacts (all 4, in-band EMG+ECG, out-of-band EOG+motion) per dataset, mode, method, decoder
    grouped: Dict[Tuple[str, str, str, str, str], List[float]] = defaultdict(list)
    delta_grouped: Dict[Tuple[str, str, str, str, str], List[float]] = defaultdict(list)
    for (ds, mode, art, snr_tag, mdec), vals in perf_buckets.items():
        parts = mdec.split("|")
        method, dec_key = parts[0], parts[1]
        is_delta = len(parts) == 3 and parts[2] == "delta"
        art_group = "inband_EMG_ECG" if art in ("EMG", "ECG") else "outband_EOG_motion"
        for ag in ("all4", art_group, art):
            target = delta_grouped if is_delta else grouped
            target[(ds, mode, ag, method, dec_key)].extend(vals)
            if snr_tag in ("-7.0", "-5.0"):
                target[(ds, f"{mode}_severe(-7,-5)", ag, method, dec_key)].extend(vals)

    for (ds, mode, ag, method, dec_key), vals in sorted(grouped.items()):
        mu, sd = _mean_std(vals)
        d_mu, d_sd = _mean_std(delta_grouped.get((ds, mode, ag, method, dec_key), []))
        c_mu, _ = _mean_std(clean_buckets.get((ds, dec_key, "clean"), []))
        cp_mu, _ = _mean_std(cp_buckets.get((ds, method, dec_key, "cp"), []))
        rows.append(
            {
                "dataset": ds,
                "snr_mode": mode,
                "artifact_group": ag,
                "method": method,
                "decoder": dec_key,
                "clean_ba": round(c_mu, 5),
                "clean_pres_ba": round(cp_mu, 5),
                "clean_delta_pp": round((cp_mu - c_mu) * 100.0, 3) if np.isfinite(cp_mu) else float("nan"),
                "noisy_or_den_ba": round(mu, 5),
                "delta_vs_identity_pp": round(d_mu * 100.0, 3),
                "n_obs": len(vals),
            }
        )

    harm_rows: List[Dict[str, object]] = []
    hm_by_key: Dict[Tuple[str, str, str], Dict[str, float]] = defaultdict(dict)
    for (ds, cond, method, hk), vals in harm_buckets.items():
        mu, _ = _mean_std(vals)
        hm_by_key[(ds, cond, method)][hk] = round(mu, 4)
    for (ds, cond, method), metrics in sorted(hm_by_key.items()):
        harm_rows.append({"dataset": ds, "condition": cond, "method": method, **metrics})

    return rows, harm_rows


def aggregate_batch32_33(cross_dir: Path, within_dir: Path) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Aggregate Batch 3.2 (V1..V4 cross-dataset) and Batch 3.3 (within-subject bridge)."""
    rows: List[Dict[str, object]] = []
    harm_rows: List[Dict[str, object]] = []

    def _collect_eval_files(tag: str, eval_ds: str, files: List[Path], is_within: bool = False):
        acc: Dict[Tuple[str, str, str, str], List[float]] = defaultdict(list)
        delta_acc: Dict[Tuple[str, str, str, str], List[float]] = defaultdict(list)
        clean_acc: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        cp_acc: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        harm_acc: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)

        for jf in files:
            d = json.loads(jf.read_text(encoding="utf-8"))
            if d.get("status") != "complete":
                continue
            for dec_key, m in d.get("clean", {}).items():
                clean_acc[(tag, dec_key)].append(float(m["balanced_accuracy"]))

            if not is_within:
                cp_m = d.get("clean_preservation", {})
                for dec_key, m in cp_m.get("metrics", {}).items():
                    cp_acc[(tag, dec_key)].append(float(m["balanced_accuracy"]))
                for hk, hv in cp_m.get("harmonics", {}).items():
                    harm_acc[(tag, "clean", hk)].append(float(hv))
                for mode in ("broadband", "inband_8_80", "composite"):
                    for ck, entry in d.get(mode, {}).items():
                        art, snr_s = ck.rsplit("_", 1)
                        snr_tag = snr_s.replace("dB", "")
                        ag_list = ["all"] if mode == "composite" else ["all4", "inband_EMG_ECG" if art in ("EMG", "ECG") else "outband_EOG_motion", art]
                        for dec_key, m in entry.get("denoised", {}).items():
                            ba = float(m["balanced_accuracy"])
                            ba_n = float(entry["noisy"][dec_key]["balanced_accuracy"])
                            for ag in ag_list:
                                acc[(tag, mode, ag, dec_key)].append(ba)
                                delta_acc[(tag, mode, ag, dec_key)].append(ba - ba_n)
                                if snr_tag in ("-7.0", "-5.0"):
                                    acc[(tag, f"{mode}_severe(-7,-5)", ag, dec_key)].append(ba)
                                    delta_acc[(tag, f"{mode}_severe(-7,-5)", ag, dec_key)].append(ba - ba_n)
                        if "harmonics_denoised" in entry and (mode == "composite" or (art == "EMG" and snr_tag == "-5.0")):
                            for hk, hv in entry["harmonics_denoised"].items():
                                harm_acc[(tag, f"{mode}_{ck}", hk)].append(float(hv))
            else:
                # Within-subject file has multiple methods under clean_preservation & methods
                for mname, cp_m in d.get("clean_preservation", {}).items():
                    for dec_key, m in cp_m.get("metrics", {}).items():
                        cp_acc[(mname, dec_key)].append(float(m["balanced_accuracy"]))
                    for hk, hv in cp_m.get("harmonics", {}).items():
                        harm_acc[(mname, "clean", hk)].append(float(hv))
                for mode in ("broadband", "inband_8_80", "composite"):
                    for ck, entry in d.get(mode, {}).items():
                        art, snr_s = ck.rsplit("_", 1)
                        snr_tag = snr_s.replace("dB", "")
                        ag_list = ["all"] if mode == "composite" else ["all4", "inband_EMG_ECG" if art in ("EMG", "ECG") else "outband_EOG_motion", art]
                        for mname, m_entry in entry.get("methods", {}).items():
                            for dec_key, m in m_entry.get("metrics", {}).items():
                                ba = float(m["balanced_accuracy"])
                                ba_n = float(entry["noisy"][dec_key]["balanced_accuracy"])
                                for ag in ag_list:
                                    acc[(mname, mode, ag, dec_key)].append(ba)
                                    delta_acc[(mname, mode, ag, dec_key)].append(ba - ba_n)
                                    if snr_tag in ("-7.0", "-5.0"):
                                        acc[(mname, f"{mode}_severe(-7,-5)", ag, dec_key)].append(ba)
                                        delta_acc[(mname, f"{mode}_severe(-7,-5)", ag, dec_key)].append(ba - ba_n)
                            if "harmonics" in m_entry and (mode == "composite" or (art == "EMG" and snr_tag == "-5.0")):
                                for hk, hv in m_entry["harmonics"].items():
                                    harm_acc[(mname, f"{mode}_{ck}", hk)].append(float(hv))

        for (mname, mode, ag, dec_key), vals in sorted(acc.items()):
            mu, _ = _mean_std(vals)
            d_mu, _ = _mean_std(delta_acc[(mname, mode, ag, dec_key)])
            c_key = (tag, dec_key)
            c_mu, _ = _mean_std(clean_acc.get(c_key, []))
            cp_mu, _ = _mean_std(cp_acc.get((mname, dec_key), []))
            rows.append(
                {
                    "eval_dataset": eval_ds,
                    "protocol_group": "within_subject_bridge" if is_within else "cross_dataset_zero_shot",
                    "method": mname,
                    "snr_mode": mode,
                    "artifact_group": ag,
                    "decoder": dec_key,
                    "clean_ba": round(c_mu, 5),
                    "clean_pres_ba": round(cp_mu, 5),
                    "clean_delta_pp": round((cp_mu - c_mu) * 100.0, 3) if np.isfinite(cp_mu) else float("nan"),
                    "denoised_ba": round(mu, 5),
                    "delta_vs_noisy_pp": round(d_mu * 100.0, 3),
                    "n_obs": len(vals),
                }
            )

        hm_by_key: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(dict)
        for (mname, cond, hk), vals in harm_acc.items():
            mu, _ = _mean_std(vals)
            hm_by_key[(mname, cond)][hk] = round(mu, 4)
        for (mname, cond), metrics in sorted(hm_by_key.items()):
            harm_rows.append({"dataset": eval_ds, "condition": cond, "method": mname, **metrics})

    if cross_dir.is_dir():
        for dir_dir in sorted(cross_dir.iterdir()):
            if not dir_dir.is_dir():
                continue
            eval_ds = "ssvep_beta" if dir_dir.name == "bench2beta" else "ssvep_bench"
            for var_dir in sorted(dir_dir.iterdir()):
                ev_dir = var_dir / "eval_subjects"
                if ev_dir.is_dir():
                    _collect_eval_files(var_dir.name, eval_ds, sorted(ev_dir.glob("*.json")), is_within=False)

    if within_dir.is_dir():
        for ds_dir in sorted(within_dir.iterdir()):
            if ds_dir.is_dir():
                _collect_eval_files("within", ds_dir.name, sorted(ds_dir.glob("*.json")), is_within=True)

    return rows, harm_rows


def aggregate_batch34(ct_dir: Path) -> List[Dict[str, object]]:
    """Aggregate Batch 3.4 (Cross-task blind DenoFlow on MI 22-ch & Sleep 1-ch)."""
    rows: List[Dict[str, object]] = []

    # 1. MI (mi_bci)
    mi_dir = ct_dir / "mi_bci"
    if mi_dir.is_dir():
        acc: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
        delta_acc: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
        clean_acc: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        cp_acc: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        for jf in sorted(mi_dir.glob("*.json")):
            d = json.loads(jf.read_text(encoding="utf-8"))
            if d.get("status") != "complete":
                continue
            for par, ps in d.get("paradigms", {}).items():
                for dk, m in ps.get("clean", {}).items():
                    clean_acc[(par, dk)].append(float(m["balanced_accuracy"]))
                for dk, m in ps.get("clean_preservation", {}).items():
                    cp_acc[(par, dk)].append(float(m["balanced_accuracy"]))
                for section, bucket_tag in (("conditions", "standard_4art"), ("composite", "composite_EOG+EMG")):
                    for ck, entry in ps.get(section, {}).items():
                        art = ck.rsplit("_", 1)[0]
                        for dk, m in entry.get("denoised", {}).items():
                            ba = float(m["balanced_accuracy"])
                            ba_n = float(entry["noisy"][dk]["balanced_accuracy"])
                            acc[(par, bucket_tag, dk)].append(ba)
                            delta_acc[(par, bucket_tag, dk)].append(ba - ba_n)
                            if section == "conditions":
                                acc[(par, art, dk)].append(ba)
                                delta_acc[(par, art, dk)].append(ba - ba_n)
        for (par, cond_tag, dk), vals in sorted(acc.items()):
            mu, _ = _mean_std(vals)
            d_mu, _ = _mean_std(delta_acc[(par, cond_tag, dk)])
            c_mu, _ = _mean_std(clean_acc[(par, dk)])
            cp_mu, _ = _mean_std(cp_acc[(par, dk)])
            rows.append(
                {
                    "task": "mi",
                    "dataset": "mi_bci",
                    "paradigm": par,
                    "method": "DenoFlow_MC_ComplexSpec",
                    "condition_group": cond_tag,
                    "decoder": dk,
                    "metric": "balanced_accuracy",
                    "clean_score": round(c_mu, 5),
                    "clean_pres_score": round(cp_mu, 5),
                    "clean_delta_pp": round((cp_mu - c_mu) * 100.0, 3),
                    "denoised_score": round(mu, 5),
                    "delta_vs_noisy_pp": round(d_mu * 100.0, 3),
                    "n_obs": len(vals),
                }
            )

    # 2. Sleep (mass2sleepedf & sleepedf2mass)
    sl_root = ct_dir / "sleep"
    if sl_root.is_dir():
        for dir_dir in sorted(sl_root.iterdir()):
            ev_dir = dir_dir / "eval_folds"
            if not ev_dir.is_dir():
                continue
            acc_s: Dict[Tuple[str, str], List[float]] = defaultdict(list)
            delta_s: Dict[Tuple[str, str], List[float]] = defaultdict(list)
            clean_s: Dict[str, List[float]] = defaultdict(list)
            cp_s: Dict[str, List[float]] = defaultdict(list)
            eval_ds = ""
            for jf in sorted(ev_dir.glob("*.json")):
                d = json.loads(jf.read_text(encoding="utf-8"))
                if d.get("status") != "complete":
                    continue
                eval_ds = str(d.get("eval_dataset", dir_dir.name))
                for dk, m in d.get("clean", {}).items():
                    clean_s[dk].append(float(m["macro_f1"]))
                for dk, m in d.get("clean_preservation", {}).items():
                    cp_s[dk].append(float(m["macro_f1"]))
                for section, bucket_tag in (("conditions", "standard_4art"), ("composite", "composite_EOG+EMG")):
                    for ck, entry in d.get(section, {}).items():
                        art = ck.rsplit("_", 1)[0]
                        for dk, m in entry.get("denoised", {}).items():
                            f1 = float(m["macro_f1"])
                            f1_n = float(entry["noisy"][dk]["macro_f1"])
                            acc_s[(bucket_tag, dk)].append(f1)
                            delta_s[(bucket_tag, dk)].append(f1 - f1_n)
                            if section == "conditions":
                                acc_s[(art, dk)].append(f1)
                                delta_s[(art, dk)].append(f1 - f1_n)
            for (cond_tag, dk), vals in sorted(acc_s.items()):
                mu, _ = _mean_std(vals)
                d_mu, _ = _mean_std(delta_s[(cond_tag, dk)])
                c_mu, _ = _mean_std(clean_s[dk])
                cp_mu, _ = _mean_std(cp_s[dk])
                rows.append(
                    {
                        "task": "sleep",
                        "dataset": eval_ds,
                        "paradigm": f"cross_dataset({dir_dir.name})",
                        "method": "DenoFlow_1D_ComplexSpec_NoAlpha",
                        "condition_group": cond_tag,
                        "decoder": dk,
                        "metric": "macro_f1",
                        "clean_score": round(c_mu, 5),
                        "clean_pres_score": round(cp_mu, 5),
                        "clean_delta_pp": round((cp_mu - c_mu) * 100.0, 3),
                        "denoised_score": round(mu, 5),
                        "delta_vs_noisy_pp": round(d_mu * 100.0, 3),
                        "n_obs": len(vals),
                    }
                )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=Path("runs/phase3"))
    p.add_argument("--out-dir", type=Path, default=Path("leaderboard"))
    args = p.parse_args()

    b31_rows, b31_harm = aggregate_batch31(args.runs_dir / "ssvep_interface_audit") if (args.runs_dir / "ssvep_interface_audit").is_dir() else ([], [])
    b32_rows, b32_harm = aggregate_batch32_33(args.runs_dir / "ssvep_denoflow_cross", args.runs_dir / "ssvep_within_subject_bridge")
    b34_rows = aggregate_batch34(args.runs_dir / "cross_task_denoflow") if (args.runs_dir / "cross_task_denoflow").is_dir() else []

    _write_csv(args.out_dir / "ssvep_interface_audit_v1.csv", b31_rows)
    _write_csv(args.out_dir / "ssvep_denoflow_ablation_v1.csv", b32_rows)
    _write_csv(args.out_dir / "ssvep_harmonic_retention_v1.csv", b31_harm + b32_harm)
    _write_csv(args.out_dir / "denoflow_cross_task_v1.csv", b34_rows)

    # Also emit concise Markdown summary table for direct paper / README inclusion
    md_lines = ["# MTB-EEG Phase 3 Summary: SSVEP Mechanism, DenoFlow Ablation & Cross-Task Cure\n"]
    if b32_rows:
        md_lines.append("## 1. SSVEP DenoFlow Ablation Ladder & Within-Subject Bridge (P1 Frozen Decoders)\n")
        md_lines.append("| Dataset | Protocol | Method | SNR Mode | Artifact Group | Decoder | Clean (%) | ΔClean (pp) | Denoised (%) | Gain vs Noisy (pp) |")
        md_lines.append("|---|---|---|---|---|---|---:|---:|---:|---:|")
        for r in b32_rows:
            if r["decoder"].startswith("frozen_clean/") and r["artifact_group"] in ("all4", "inband_EMG_ECG", "all") and r["snr_mode"] in ("broadband", "inband_8_80", "composite"):
                md_lines.append(
                    f"| {r['eval_dataset']} | {r['protocol_group']} | {r['method']} | {r['snr_mode']} | {r['artifact_group']} | {r['decoder'].split('/')[-1]} "
                    f"| {r['clean_ba']*100:.2f} | {r['clean_delta_pp']:+.2f} | {r['denoised_ba']*100:.2f} | {r['delta_vs_noisy_pp']:+.2f} |"
                )
        md_lines.append("")
    if b34_rows:
        md_lines.append("## 2. Cross-Task Blind DenoFlow Generalization (MI 22-ch LOSO & Sleep Cross-Dataset, No Manual Alpha)\n")
        md_lines.append("| Task | Dataset | Paradigm | Condition | Decoder | Clean (%) | ΔClean (pp) | Denoised (%) | Gain vs Noisy (pp) |")
        md_lines.append("|---|---|---|---|---|---:|---:|---:|---:|")
        for r in b34_rows:
            if r["condition_group"] in ("standard_4art", "composite_EOG+EMG"):
                md_lines.append(
                    f"| {r['task']} | {r['dataset']} | {r['paradigm']} | {r['condition_group']} | {r['decoder']} "
                    f"| {r['clean_score']*100:.2f} | {r['clean_delta_pp']:+.2f} | {r['denoised_score']*100:.2f} | {r['delta_vs_noisy_pp']:+.2f} |"
                )
        md_lines.append("")
    (args.out_dir / "phase3_summary_v1.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(
        f"Aggregated Phase 3: b31={len(b31_rows)} rows, b32/33={len(b32_rows)} rows, "
        f"harmonics={len(b31_harm)+len(b32_harm)} rows, cross_task={len(b34_rows)} rows",
        flush=True,
    )


if __name__ == "__main__":
    main()
