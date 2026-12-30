"""Compute exact unit-paired statistical inference (5,000x bootstrap 95% CI, Wilcoxon signed-rank,
Holm-Bonferroni q, positive-unit ratio, per-artifact & per-SNR highlights, Spearman correlations)
from 100%-complete MTB-EEG v2.1 shards (3,931 JSONs).
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import csv
import glob
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import spearmanr, wilcoxon

from aggregate_v21_benchmark import ARTIFACTS, MODEL_FAMILY, SNR_10, TASK_META, _extract_unit, bootstrap_ci


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        prev = max(prev, val)
        adj[idx] = prev
    return [float(x) for x in adj]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, default=paths().output_root / "phase9_snr10_v21")
    ap.add_argument("--out-dir", type=Path, default=package_root() / "leaderboard/v21_snr10_final")
    args = ap.parse_args()

    rows: List[dict] = []
    for track in ("classical_snr10", "track1_zs_snr10", "track2_ft_snr10_cleanreg"):
        for task_key, meta in TASK_META.items():
            tdir = args.run_root / track / meta["dir"]
            if not tdir.is_dir():
                continue
            for prot in ("P1", "P2"):
                grp_rows = []
                grp_p = []
                for model_name in sorted(os.listdir(tdir)):
                    mdir = tdir / model_name
                    if not mdir.is_dir():
                        continue
                    loaded = []
                    for fp in sorted(glob.glob(str(mdir / "*.json"))):
                        try:
                            d = json.loads(Path(fp).read_text(encoding="utf-8"))
                            if d.get("status") == "complete":
                                loaded.append(d)
                        except Exception:
                            continue
                    units = [u for u in (_extract_unit(task_key, d, prot) for d in loaded) if u is not None]
                    if not units:
                        continue
                    gains = np.array([u["gain_mean"] for u in units], dtype=np.float64)
                    cleans = np.array([u["clean_delta"] for u in units], dtype=np.float64)
                    lo, hi = bootstrap_ci(gains, n_boot=5000, seed=42)
                    clo, chi = bootstrap_ci(cleans, n_boot=5000, seed=42)
                    nz = gains[np.abs(gains) > 1e-12]
                    if len(nz) >= 5:
                        try:
                            _, pval = wilcoxon(nz, alternative="two-sided")
                            pval = float(pval)
                        except Exception:
                            pval = 1.0
                    else:
                        pval = 1.0
                    pos_cnt = int(np.sum(gains > 0))
                    # CGR = mean(gain) / mean(clean - noisy)
                    loss_mean = float(np.mean([u["clean"] - u["noisy_mean"] for u in units]))
                    cgr_pct = (float(np.mean(gains)) / loss_mean * 100.0) if abs(loss_mean) > 1e-6 else float("nan")
                    # Extreme SNR -7 vs +2 dB
                    g_m7 = float(np.mean([u["by_snr_den"][-7.0] - u["by_snr_noisy"][-7.0] for u in units if -7.0 in u["by_snr_den"]]))
                    g_p2 = float(np.mean([u["by_snr_den"][2.0] - u["by_snr_noisy"][2.0] for u in units if 2.0 in u["by_snr_den"]]))
                    grp_p.append(pval)
                    grp_rows.append({
                        "track": track, "task": task_key, "protocol": prot, "model": model_name,
                        "n_units": len(units), "pos_units": pos_cnt,
                        "gain_pp": round(float(np.mean(gains)), 2),
                        "ci95_lo": round(lo, 2), "ci95_hi": round(hi, 2),
                        "cgr_pct": round(cgr_pct, 1),
                        "clean_pp": round(float(np.mean(cleans)), 2),
                        "clean_ci_lo": round(clo, 2), "clean_ci_hi": round(chi, 2),
                        "gain_m7db": round(g_m7, 2), "gain_p2db": round(g_p2, 2),
                        "wilcoxon_p": round(pval, 6),
                        "holm_q": 1.0,
                        "cc": round(float(np.nanmean([u["cc"] for u in units])), 4),
                        "rrmse": round(float(np.nanmean([u["rrmse"] for u in units])), 4),
                        "delta_snr_db": round(float(np.nanmean([u["delta_snr_db"] for u in units])), 2),
                    })
                qvals = holm_adjust(grp_p)
                for r, q in zip(grp_rows, qvals):
                    r["holm_q"] = round(q, 6)
                rows.extend(grp_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "v21_paired_stats.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Also compute cross-model Spearman correlations (CC, RRMSE, delta_snr_db vs gain_pp) per task
    corr_rows = []
    for track in ("track1_zs_snr10", "track2_ft_snr10_cleanreg"):
        for prot in ("P1", "P2"):
            for tk in ("mi", "openbmi", "emotion", "sleep", "ssvep_deep", "ssvep_all"):
                sub = [r for r in rows if r["track"] == track and r["protocol"] == prot and r["task"] == tk]
                if len(sub) < 5:
                    continue
                ys = [r["gain_pp"] for r in sub]
                for sig_k in ("cc", "rrmse", "delta_snr_db"):
                    xs = [r[sig_k] for r in sub]
                    rho, p = spearmanr(xs, ys)
                    corr_rows.append({
                        "track": track, "protocol": prot, "task": tk, "metric": sig_k,
                        "n_models": len(sub), "spearman_rho": round(float(rho), 4), "p_value": round(float(p), 5),
                    })
    out_corr = args.out_dir / "v21_signal_task_spearman.csv"
    with out_corr.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(corr_rows[0].keys()))
        w.writeheader()
        w.writerows(corr_rows)
    print(f"[v21 Stats DONE] paired={len(rows)} corr={len(corr_rows)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
