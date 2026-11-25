"""Aggregate Phase 6 ("Robust & Deployable MTB-EEG v1.2") across all 5 suites (198 shards).

Produces:
  - leaderboard/phase6_robust_usable_v1.csv
  - leaderboard/phase6_robust_usable_v1.md
  - leaderboard/phase6_paired_stats_v1.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon


def _bootstrap_ci(diff_pp: np.ndarray, n_boot: int = 5000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.RandomState(seed)
    n = len(diff_pp)
    if n <= 1:
        v = float(diff_pp.mean()) if n == 1 else 0.0
        return v, v
    idx = rng.randint(0, n, size=(n_boot, n))
    means = diff_pp[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _paired_test(a_pp: Sequence[float], b_pp: Sequence[float]) -> Dict[str, float]:
    d = np.asarray(a_pp, dtype=np.float64) - np.asarray(b_pp, dtype=np.float64)
    mean_d = float(d.mean())
    lo, hi = _bootstrap_ci(d)
    if len(d) >= 5 and not np.allclose(d, 0.0):
        try:
            _, pval = wilcoxon(d, zero_method="zsplit", alternative="two-sided")
            p = float(pval)
        except Exception:
            p = 1.0
    else:
        p = float("nan")
    return {
        "n_units": int(len(d)),
        "mean_diff_pp": round(mean_d, 3),
        "ci95_low_pp": round(lo, 3),
        "ci95_high_pp": round(hi, 3),
        "wilcoxon_p": round(p, 6) if not np.isnan(p) else float("nan"),
        "win_count": int(np.sum(d > 1e-9)),
        "loss_count": int(np.sum(d < -1e-9)),
    }


def _extract_unit_metrics(
    shards: List[dict],
    decoder_keys: Sequence[str],
    has_badch: bool = True,
) -> Dict[str, Dict[str, List[float]]]:
    """Return per-method lists of per-subject/fold delta metrics (in percentage points)."""
    if not shards:
        return {}
    methods = list(shards[0]["methods"].keys())
    out: Dict[str, Dict[str, List[float]]] = {
        m: {
            "clean_delta_pp": [],
            "mild_gain_pp": [],
            "core3_gain_pp": [],
            "comp_gain_pp": [],
            "comp_m5_gain_pp": [],
            "burst_gain_pp": [],
            "badch_gain_pp": [],
            "stream_gain_pp": [],
            "latency_ms": [],
        }
        for m in methods
    }

    for sh in shards:
        keys = [k for k in decoder_keys if k in sh["clean"]]
        if not keys:
            continue
        c_mean = float(np.mean([sh["clean"][k] for k in keys]))
        n_mild = float(np.mean([sh["noisy"]["mild_p5_mean"][k] for k in keys]))
        n_core = float(np.mean([sh["noisy"]["core3_mean"][k] for k in keys]))
        n_comp = float(np.mean([sh["noisy"]["comp_mean"][k] for k in keys]))
        n_cm5 = float(np.mean([sh["noisy"]["comp_m5"][k] for k in keys]))
        n_bst = float(np.mean([sh["noisy"]["burst_25pct"][k] for k in keys]))
        n_bad = float(np.mean([sh["noisy"]["badch_pop"][k] for k in keys])) if (has_badch and "badch_pop" in sh["noisy"]) else 0.0

        for m in methods:
            md = sh["methods"][m]
            d_cp = float(np.mean([md["clean_pres"][k] for k in keys]))
            d_mild = float(np.mean([md["mild_p5_mean"][k] for k in keys]))
            d_core = float(np.mean([md["core3_mean"][k] for k in keys]))
            d_comp = float(np.mean([md["comp_mean"][k] for k in keys]))
            d_cm5 = float(np.mean([md["comp_m5"][k] for k in keys]))
            d_bst = float(np.mean([md["burst_25pct"][k] for k in keys]))
            d_stream = float(np.mean([md["stream_gain_pp"][k] for k in keys]))

            out[m]["clean_delta_pp"].append((d_cp - c_mean) * 100.0)
            out[m]["mild_gain_pp"].append((d_mild - n_mild) * 100.0)
            out[m]["core3_gain_pp"].append((d_core - n_core) * 100.0)
            out[m]["comp_gain_pp"].append((d_comp - n_comp) * 100.0)
            out[m]["comp_m5_gain_pp"].append((d_cm5 - n_cm5) * 100.0)
            out[m]["burst_gain_pp"].append((d_bst - n_bst) * 100.0)
            if has_badch and "badch_pop" in md:
                d_bad = float(np.mean([md["badch_pop"][k] for k in keys]))
                out[m]["badch_gain_pp"].append((d_bad - n_bad) * 100.0)
            out[m]["stream_gain_pp"].append(d_stream)
            out[m]["latency_ms"].append(float(md["latency_ms"]))
    return out


def _load_shards(paths: Sequence[Path]) -> List[dict]:
    out = []
    for p in sorted(paths):
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("status") == "complete":
                out.append(d)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/phase6_robust_usable"))
    ap.add_argument("--out-dir", type=Path, default=Path("leaderboard"))
    args = ap.parse_args()

    r = args.runs_dir
    suites = [
        (
            "SSVEP_Bench35_1p0s_P1",
            _load_shards(list((r / "ssvep" / "beta2bench" / "eval_subjects").glob("S*.json"))),
            ["frozen_clean/none/FBCCA", "frozen_clean/none/CNNFormer", "frozen_clean/none/SSVEPformer"],
            True,
        ),
        (
            "SSVEP_Bench35_0p5s_HighITR",
            _load_shards(list((r / "ssvep" / "beta2bench" / "eval_subjects").glob("S*.json"))),
            ["frozen_clean/none/FBCCA_0p5s"],
            True,
        ),
        (
            "SSVEP_BETA70_1p0s_P1",
            _load_shards(list((r / "ssvep" / "bench2beta" / "eval_subjects").glob("S*.json"))),
            ["frozen_clean/none/FBCCA", "frozen_clean/none/CNNFormer", "frozen_clean/none/SSVEPformer"],
            True,
        ),
        (
            "SSVEP_BETA70_0p5s_HighITR",
            _load_shards(list((r / "ssvep" / "bench2beta" / "eval_subjects").glob("S*.json"))),
            ["frozen_clean/none/FBCCA_0p5s"],
            True,
        ),
        (
            "MI_BCIC2a_9Subj_P1",
            _load_shards(list((r / "mi_bci").glob("A*.json"))),
            ["frozen_clean/none/EEGNetRef", "frozen_clean/none/IFNet"],
            True,
        ),
        (
            "MI_BCIC2a_9Subj_P2_NA",
            _load_shards(list((r / "mi_bci").glob("A*.json"))),
            ["noise_augmented/none/EEGNetRef", "noise_augmented/none/IFNet"],
            True,
        ),
        (
            "MI_OpenBMI_54Subj_P1",
            _load_shards(list((r / "openbmi_mi").glob("S*.json"))),
            ["frozen_clean/none/EEGNetRef", "frozen_clean/none/IFNet"],
            True,
        ),
        (
            "MI_OpenBMI_54Subj_P2_NA",
            _load_shards(list((r / "openbmi_mi").glob("S*.json"))),
            ["noise_augmented/none/EEGNetRef", "noise_augmented/none/IFNet"],
            True,
        ),
        (
            "Sleep_MASS_SS3_5Fold_P1",
            _load_shards(list((r / "sleep" / "sleepedf2mass" / "eval_folds").glob("fold_*.json"))),
            ["frozen_clean/none/AttnSleep", "frozen_clean/none/DeepSleepNet"],
            False,
        ),
        (
            "Sleep_EDF78_5Fold_P1",
            _load_shards(list((r / "sleep" / "mass2sleepedf" / "eval_folds").glob("fold_*.json"))),
            ["frozen_clean/none/AttnSleep", "frozen_clean/none/DeepSleepNet"],
            False,
        ),
        (
            "Emotion_DEAP_20Subj_P1",
            _load_shards(list((r / "emotion_deap").glob("sub*.json"))),
            ["FC/V_TS", "FC/A_TS", "FC/V_DC", "FC/A_DC"],
            True,
        ),
        (
            "Emotion_DEAP_20Subj_P2_NA",
            _load_shards(list((r / "emotion_deap").glob("sub*.json"))),
            ["NA/V_TS", "NA/A_TS", "NA/V_DC", "NA/A_DC"],
            True,
        ),
    ]

    rows: List[dict] = []
    paired_rows: List[dict] = []

    for suite_name, shards, dec_keys, has_bad in suites:
        if not shards:
            print(f"[WARN] No shards found for {suite_name}")
            continue
        um = _extract_unit_metrics(shards, dec_keys, has_badch=has_bad)
        for m, vecs in um.items():
            row = {
                "suite": suite_name,
                "n_units": len(shards),
                "method": m,
                "clean_delta_pp": round(float(np.mean(vecs["clean_delta_pp"])), 2),
                "mild_p5_gain_pp": round(float(np.mean(vecs["mild_gain_pp"])), 2),
                "core3_gain_pp": round(float(np.mean(vecs["core3_gain_pp"])), 2),
                "comp_gain_pp": round(float(np.mean(vecs["comp_gain_pp"])), 2),
                "comp_m5_gain_pp": round(float(np.mean(vecs["comp_m5_gain_pp"])), 2),
                "burst_25pct_gain_pp": round(float(np.mean(vecs["burst_gain_pp"])), 2),
                "badch_pop_gain_pp": round(float(np.mean(vecs["badch_gain_pp"])), 2) if vecs["badch_gain_pp"] else "",
                "stream_gain_pp": round(float(np.mean(vecs["stream_gain_pp"])), 2),
                "latency_ms": round(float(np.mean(vecs["latency_ms"])), 2),
            }
            rows.append(row)

        # Paired tests: 1) Every +SafeGate vs its base method
        for m in list(um.keys()):
            if m.endswith("+SafeGate"):
                base_m = m[: -len("+SafeGate")]
                if base_m not in um:
                    # Check OpenBMI shortened alias
                    for cand in um:
                        if cand.startswith(base_m):
                            base_m = cand
                            break
                if base_m in um:
                    for metric_k in ("clean_delta_pp", "stream_gain_pp", "burst_gain_pp", "badch_gain_pp"):
                        if um[m][metric_k] and um[base_m][metric_k]:
                            st = _paired_test(um[m][metric_k], um[base_m][metric_k])
                            paired_rows.append({"suite": suite_name, "metric": metric_k, "method_a": m, "method_b": base_m, **st})

        # Paired tests: 2) SpatialBandFlow vs DenoFlow_MC & BandRouteNet
        if "SpatialBandFlow" in um:
            for ref in ("DenoFlow_MC", "BandRouteNet_TaskBlind"):
                if ref in um:
                    for metric_k in ("core3_gain_pp", "comp_gain_pp", "stream_gain_pp", "clean_delta_pp"):
                        st = _paired_test(um["SpatialBandFlow"][metric_k], um[ref][metric_k])
                        paired_rows.append({"suite": suite_name, "metric": metric_k, "method_a": "SpatialBandFlow", "method_b": ref, **st})
        if "SpatialBandFlow_ZeroShot_BCIC2a" in um:
            for ref in ("BandRouteNet_ZeroShot_BCIC2a", "ASR", "EEGDnet_Oracle", "SpatialBandFlow_OpenBMI_CV"):
                if ref in um:
                    for metric_k in ("core3_gain_pp", "comp_gain_pp", "stream_gain_pp"):
                        st = _paired_test(um["SpatialBandFlow_ZeroShot_BCIC2a"][metric_k], um[ref][metric_k])
                        paired_rows.append(
                            {"suite": suite_name, "metric": metric_k, "method_a": "SpatialBandFlow_ZeroShot_BCIC2a", "method_b": ref, **st}
                        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "phase6_robust_usable_v1.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    p_path = args.out_dir / "phase6_paired_stats_v1.csv"
    if paired_rows:
        with p_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
            w.writeheader()
            w.writerows(paired_rows)

    md_lines = [
        "# MTB-EEG v1.2 Phase 6 Leaderboard: Robustness, Stream Utility & Montage-Agnostic Generalization",
        "",
        "All gains and clean deltas are in **percentage points (pp)** across frozen task decoders (`P1`, plus `P2` on DEAP).",
        "- **`stream_gain_pp`**: Expected net continuous-stream utility (`50% Clean + 25% Mild +5dB + 25% Severe -5dB Composite`; `70/15/15` for overnight PSG).",
        "- **`burst_25pct_gain_pp`**: Non-stationary localized artifact burst (`25%` duty cycle at `-5 dB`, `75%` pristine EEG).",
        "- **`badch_pop_gain_pp`**: Single-electrode hardware impedance pop (`8x` RMS spike + `1/f` drift) superimposed on `0 dB` EMG.",
        "",
        "| Suite | N | Method | Clean Δ | Mild +5dB | Core-3 Gain | Comp Gain | Burst-25% | BadCh-Pop | Stream Gain | Latency (ms) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r_item in rows:
        bad_str = f"{r_item['badch_pop_gain_pp']:+.2f}" if r_item["badch_pop_gain_pp"] != "" else "N/A (1-ch)"
        md_lines.append(
            f"| `{r_item['suite']}` | {r_item['n_units']} | `{r_item['method']}` | "
            f"{r_item['clean_delta_pp']:+.2f} | {r_item['mild_p5_gain_pp']:+.2f} | "
            f"{r_item['core3_gain_pp']:+.2f} | {r_item['comp_gain_pp']:+.2f} | "
            f"{r_item['burst_25pct_gain_pp']:+.2f} | {bad_str} | "
            f"**{r_item['stream_gain_pp']:+.2f}** | {r_item['latency_ms']:.2f} |"
        )

    (args.out_dir / "phase6_robust_usable_v1.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {csv_path} and {len(paired_rows)} paired tests to {p_path}")


if __name__ == "__main__":
    main()
