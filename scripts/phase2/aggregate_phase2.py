"""Phase 2 & Legacy Unified Aggregator for MTB-EEG v1.0 Leaderboards and Paper Tables.

Merges:
  1. Legacy 10-SNR (-7..+2 dB) report cells (`corrected_report_r3_20261110`)
  2. Legacy +5.0 dB historical manifests (MI, Sleep generic, DEAP matched-budget)
  3. Phase 2 shards (`sleep_extended`, `mi_extended`, `ssvep_full`, `deap_5model`, `stress_tests`)

Outputs unit-paired (no pseudoreplication) summaries with 5,000x cluster bootstrap
95% CIs, paired Wilcoxon signed-rank p-values, and Holm-Bonferroni q-values under
`leaderboard/`.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Allow running both with installed mtb_eeg and straight from repo checkout
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from mtb_eeg.metrics.stats import holm_bonferroni, paired_wilcoxon, summarize_unit_metric
from mtb_eeg.reporting.tables import render_latex_table, render_markdown_leaderboard

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
TEN_SNRS = (-7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0)
ELEVEN_SNRS = (-7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0)
CORE_3SNRS = (-5.0, 0.0, 5.0)
RESIDUAL_INTERFACE = {"AttnSleep": "residual_alpha0.5", "DeepSleepNet": "residual_alpha0.2"}

SUMMARY_FIELDS = [
    "suite",
    "task",
    "dataset",
    "paradigm",
    "decoder",
    "endpoint",
    "protocol",
    "interface",
    "metric",
    "snr_grid",
    "model",
    "n_units",
    "clean_score",
    "clean_score_ci_low",
    "clean_score_ci_high",
    "noisy_score",
    "noisy_score_ci_low",
    "noisy_score_ci_high",
    "system_score",
    "system_score_ci_low",
    "system_score_ci_high",
    "corruption_loss",
    "plugin_gain",
    "plugin_gain_ci_low",
    "plugin_gain_ci_high",
    "plugin_gain_p_wilcoxon",
    "plugin_gain_q_holm",
    "negative_gain_unit_fraction",
    "system_gain_vs_frozen",
    "system_gain_vs_frozen_ci_low",
    "system_gain_vs_frozen_ci_high",
    "clean_preservation_gain",
    "clean_preservation_ci_low",
    "clean_preservation_ci_high",
    "remaining_gap",
    "recovery_fraction",
    "rank_system_score",
]


def _write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _cell_key(rec: Dict[str, object]) -> tuple:
    return (
        str(rec["task"]),
        str(rec["dataset"]),
        str(rec["paradigm"]),
        str(rec["decoder"]),
        str(rec["endpoint"]),
        str(rec["protocol"]),
        str(rec["interface"]),
        str(rec["metric"]),
        str(rec["unit"]),
        str(rec["split"]),
        str(rec["artifact"]),
        round(float(rec["snr_db"]), 3),
        str(rec["model"]),
    )


def _norm_dataset(ds: str) -> str:
    return "DEAP" if str(ds).lower() == "deap" else str(ds)


def _make_cell(
    task: str,
    dataset: str,
    paradigm: str,
    decoder: str,
    endpoint: str,
    protocol: str,
    interface: str,
    metric: str,
    unit: str,
    split: str,
    artifact: str,
    snr_db: float,
    model: str,
    clean_score: float,
    noisy_score: float,
    system_score: float,
    frozen_noisy_score: Optional[float] = None,
    clean_pres_score: Optional[float] = None,
) -> Dict[str, object]:
    c = float(clean_score)
    n = float(noisy_score)
    y = float(system_score)
    fn = n if frozen_noisy_score is None else float(frozen_noisy_score)
    cp_gain = None if clean_pres_score is None else float(clean_pres_score) - c
    return {
        "task": task,
        "dataset": _norm_dataset(dataset),
        "paradigm": paradigm,
        "decoder": decoder,
        "endpoint": endpoint,
        "protocol": protocol,
        "interface": interface,
        "metric": metric,
        "unit": str(unit),
        "split": str(split),
        "artifact": str(artifact),
        "snr_db": round(float(snr_db), 3),
        "model": str(model),
        "clean_score": c,
        "noisy_score": n,
        "system_score": y,
        "corruption_loss": c - n,
        "plugin_gain": y - n,
        "system_gain_vs_frozen": y - fn,
        "clean_preservation_gain": cp_gain,
        "remaining_gap": c - y,
    }


def load_r3_cells(r3_dir: Path, store: Dict[tuple, Dict[str, object]]) -> int:
    """Ingest corrected_report_r3_20261110/standard_cells.csv."""
    fp = r3_dir / "standard_cells.csv"
    if not fp.is_file():
        return 0
    added = 0
    with fp.open("r", encoding="utf-8", newline="") as fh:
        r = csv.DictReader(fh)
        for row in r:
            cp = row.get("clean_preservation_gain", "")
            rec = {
                "task": row["task"],
                "dataset": _norm_dataset(row["dataset"]),
                "paradigm": row["paradigm"],
                "decoder": row["decoder"],
                "endpoint": row["endpoint"],
                "protocol": row["protocol"],
                "interface": row["interface"],
                "metric": row["metric"],
                "unit": row["unit"],
                "split": row["split"],
                "artifact": row["artifact"],
                "snr_db": round(float(row["snr_db"]), 3),
                "model": row["model"],
                "clean_score": float(row["clean_score"]),
                "noisy_score": float(row["noisy_score"]),
                "system_score": float(row["system_score"]),
                "corruption_loss": float(row["corruption_loss"]),
                "plugin_gain": float(row["plugin_gain"]),
                "system_gain_vs_frozen": float(row["system_gain_vs_frozen"]),
                "clean_preservation_gain": None if cp in ("", "None", "nan", "NaN") else float(cp),
                "remaining_gap": float(row["remaining_gap"]),
            }
            k = _cell_key(rec)
            if k not in store:
                store[k] = rec
                added += 1
    return added


def _ingest_mi_plus5(legacy_root: Path, store: Dict[tuple, Dict[str, object]]) -> int:
    added = 0
    for root_name in ("results_mi_v2_artifact_eval", "results_mi_v2_artifact_eval_5den"):
        base = legacy_root / root_name
        if not base.is_dir():
            continue
        for mp in sorted(base.glob("*/*/*/manifest.json")):
            m = json.loads(mp.read_text(encoding="utf-8"))
            ds, para, sp = m["task"], m["paradigm"], m["split"]
            cond = m.get("conditions", {})
            clean_blk = m.get("clean", {})
            for art in ARTIFACTS:
                ck = f"{art}_5.0dB"
                if ck not in cond:
                    continue
                cblk = cond[ck]
                noisy_blk = cblk.get("noisy", {})
                # Identity at +5.0 dB under P1 and P2
                for dec, pmap in noisy_blk.items():
                    fn_score = float(pmap["frozen_clean"]["balanced_accuracy"])
                    for prot in ("frozen_clean", "noise_augmented"):
                        if prot not in pmap:
                            continue
                        c_sc = float(clean_blk[dec][prot]["balanced_accuracy"])
                        n_sc = float(pmap[prot]["balanced_accuracy"])
                        rec = _make_cell(
                            "mi", ds, para, dec, "MI", prot, "native", "balanced_accuracy",
                            sp, sp, art, 5.0, "Identity", c_sc, n_sc, n_sc,
                            frozen_noisy_score=fn_score,
                        )
                        k = _cell_key(rec)
                        if k not in store:
                            store[k] = rec
                            added += 1
                # Denoisers at +5.0 dB
                for den, dblk in cblk.get("denoisers", {}).items():
                    for dec, pmap in dblk.get("classifiers", {}).items():
                        fn_score = float(noisy_blk[dec]["frozen_clean"]["balanced_accuracy"])
                        for prot, met in pmap.items():
                            if prot not in ("frozen_clean", "noise_augmented", "denoiser_aware"):
                                continue
                            if prot == "denoiser_aware":
                                c_sc = float(clean_blk[dec].get("denoiser_aware", {}).get(den, clean_blk[dec]["frozen_clean"])["balanced_accuracy"])
                                n_blk_da = noisy_blk[dec].get("denoiser_aware", {})
                                if isinstance(n_blk_da, dict) and den in n_blk_da:
                                    n_sc = float(n_blk_da[den]["balanced_accuracy"])
                                else:
                                    n_sc = fn_score
                            else:
                                c_sc = float(clean_blk[dec][prot]["balanced_accuracy"])
                                n_sc = float(noisy_blk[dec][prot]["balanced_accuracy"])
                            y_sc = float(met["balanced_accuracy"])
                            rec = _make_cell(
                                "mi", ds, para, dec, "MI", prot, "native", "balanced_accuracy",
                                sp, sp, art, 5.0, den, c_sc, n_sc, y_sc,
                                frozen_noisy_score=fn_score,
                            )
                            k = _cell_key(rec)
                            if k not in store:
                                store[k] = rec
                                added += 1
    return added


def _ingest_sleep_plus5(legacy_root: Path, store: Dict[tuple, Dict[str, object]]) -> int:
    base = legacy_root / "results_sleep_artifact_eval_v1"
    if not base.is_dir():
        return 0
    added = 0
    for mp in sorted(base.glob("*/*/*/manifest.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        ds, para, sp = m["dataset"], m["paradigm"], m["split"]
        unit = sp.rsplit("_", 1)[0] if para == "cross_night" else sp
        cond = m.get("conditions", {})
        clean_blk = m.get("clean", {})
        for art in ARTIFACTS:
            ck = f"{art}_5.0dB"
            if ck not in cond:
                continue
            cblk = cond[ck]
            noisy_blk = cblk.get("noisy", {})
            for dec, pmap in noisy_blk.items():
                fn_score = float(pmap["frozen_clean"]["macro_f1"])
                for prot in ("frozen_clean", "noise_augmented"):
                    if prot not in pmap:
                        continue
                    c_sc = float(clean_blk[dec][prot]["macro_f1"])
                    n_sc = float(pmap[prot]["macro_f1"])
                    rec = _make_cell(
                        "sleep", ds, para, dec, "sleep5", prot, "generic", "macro_f1_fixed5",
                        unit, sp, art, 5.0, "Identity", c_sc, n_sc, n_sc,
                        frozen_noisy_score=fn_score,
                    )
                    k = _cell_key(rec)
                    if k not in store:
                        store[k] = rec
                        added += 1
            for den, dblk in cblk.get("denoisers", {}).items():
                for dec, pmap in dblk.get("classifiers", {}).items():
                    fn_score = float(noisy_blk[dec]["frozen_clean"]["macro_f1"])
                    for prot, met in pmap.items():
                        if prot not in ("frozen_clean", "noise_augmented", "denoiser_aware"):
                            continue
                        if prot == "denoiser_aware":
                            c_sc = float(clean_blk[dec].get("denoiser_aware", {}).get(den, clean_blk[dec]["frozen_clean"])["macro_f1"])
                            n_da = noisy_blk[dec].get("denoiser_aware", {})
                            n_sc = float(n_da[den]["macro_f1"]) if isinstance(n_da, dict) and den in n_da else fn_score
                        else:
                            c_sc = float(clean_blk[dec][prot]["macro_f1"])
                            n_sc = float(noisy_blk[dec][prot]["macro_f1"])
                        y_sc = float(met["macro_f1"])
                        rec = _make_cell(
                            "sleep", ds, para, dec, "sleep5", prot, "generic", "macro_f1_fixed5",
                            unit, sp, art, 5.0, den, c_sc, n_sc, y_sc,
                            frozen_noisy_score=fn_score,
                        )
                        k = _cell_key(rec)
                        if k not in store:
                            store[k] = rec
                            added += 1
    return added


def _ingest_deap_legacy_plus5(legacy_root: Path, store: Dict[tuple, Dict[str, object]]) -> int:
    full_dir = legacy_root / "experiments" / "benchmark_deap_matched_20261104" / "run_r1" / "full"
    if not full_dir.is_dir():
        return 0
    dec_map = {"TS": "TSception", "DC": "DeepConvNet"}
    prot_map = {"FC": "frozen_clean", "NA": "noise_augmented"}
    # Group per-seed metrics then average over the 3 paired seeds within subject
    buckets: Dict[tuple, List[Dict[str, Optional[float]]]] = defaultdict(list)

    for sub_dir in sorted(full_dir.glob("sub*")):
        sub = str(int(sub_dir.name[3:]))
        for fam_dir in sorted(sub_dir.iterdir()):
            if "_" not in fam_dir.name:
                continue
            ep, short = fam_dir.name.split("_", 1)
            dec = dec_map[short]
            for seed_dir in sorted(fam_dir.glob("seed*")):
                fc_fp = seed_dir / "FC" / "manifest.json"
                if not fc_fp.is_file():
                    continue
                fc_met = json.loads(fc_fp.read_text(encoding="utf-8"))["metrics"]
                for arm_dir in sorted(seed_dir.iterdir()):
                    mp = arm_dir / "manifest.json"
                    if not mp.is_file():
                        continue
                    arm = arm_dir.name
                    met = json.loads(mp.read_text(encoding="utf-8"))["metrics"]
                    c_sc = float(met["clean"]["macro_f1"])
                    if arm in prot_map:
                        prot = prot_map[arm]
                        models = ("Identity", "WaveletBayes", "EEGDnet", "EEGIFNet", "SimpleCNN")
                    elif arm.startswith("DA_"):
                        prot = "denoiser_aware"
                        models = (arm[3:],)
                    else:
                        continue
                    for mod in models:
                        for art in ARTIFACTS:
                            tk = f"test/{mod}/{art}_5.0dB"
                            nk = f"test/Identity/{art}_5.0dB"
                            fk = nk
                            if tk not in met or nk not in met or fk not in fc_met:
                                continue
                            y_sc = float(met[tk]["macro_f1"])
                            n_sc = float(met[nk]["macro_f1"])
                            fn_sc = float(fc_met[fk]["macro_f1"])
                            cpk = f"clean_processed/{mod}/{art}"
                            cp_sc = float(met[cpk]["macro_f1"]) if cpk in met else None
                            bkey = ("emotion", "DEAP", "subject_dependent_trial_cv", dec, ep, prot, "locked_development_alpha", "macro_f1_fixed2", sub, sub, art, 5.0, mod)
                            buckets[bkey].append({"c": c_sc, "n": n_sc, "fn": fn_sc, "y": y_sc, "cp": cp_sc})

    added = 0
    for bkey, vals in buckets.items():
        if len(vals) < 3:
            continue
        task, ds, para, dec, ep, prot, iface, metric, unit, sp, art, snr, mod = bkey
        cp_list = [v["cp"] for v in vals if v["cp"] is not None]
        rec = _make_cell(
            task, ds, para, dec, ep, prot, iface, metric, unit, sp, art, snr, mod,
            clean_score=float(np.mean([v["c"] for v in vals])),
            noisy_score=float(np.mean([v["n"] for v in vals])),
            system_score=float(np.mean([v["y"] for v in vals])),
            frozen_noisy_score=float(np.mean([v["fn"] for v in vals])),
            clean_pres_score=float(np.mean(cp_list)) if len(cp_list) == len(vals) else None,
        )
        k = _cell_key(rec)
        if k not in store:
            store[k] = rec
            added += 1
    return added


def load_sleep_phase2_shards(run_dir: Path, allow_partial: bool, store: Dict[tuple, Dict[str, object]], sig_rows: List[dict]) -> int:
    added = 0
    for sp_file in sorted((run_dir / "shards").glob("*/*/*.json")):
        d = json.loads(sp_file.read_text(encoding="utf-8"))
        if d.get("status") != "complete" and not allow_partial:
            raise RuntimeError(f"Incomplete sleep_extended shard: {sp_file}")
        if d.get("status") != "complete":
            continue
        ds, para, sp = d["dataset"], d["paradigm"], d["split"]
        unit = sp.rsplit("_", 1)[0] if para == "cross_night" else sp
        clean_blk = d.get("clean", {})
        cp_blk = d.get("clean_preservation", {})
        for ck, cdata in d.get("conditions", {}).items():
            art = cdata["noise_type"]
            snr = float(cdata["snr_db"])
            noisy_blk = cdata.get("noisy", {})
            for mod, mdata in cdata.get("methods", {}).items():
                for iface_raw, iblk in mdata.items():
                    if not isinstance(iblk, dict) or "metrics" not in iblk:
                        continue
                    for clf_key, met in iblk["metrics"].items():
                        prot, _, dec = clf_key.split("/")
                        iface = "generic" if iface_raw == "generic" else RESIDUAL_INTERFACE[dec]
                        c_sc = float(clean_blk[clf_key]["macro_f1"])
                        n_sc = float(noisy_blk[clf_key]["macro_f1"])
                        fn_sc = float(noisy_blk[f"frozen_clean/none/{dec}"]["macro_f1"])
                        cp_key = f"{mod}/all" if f"{mod}/all" in cp_blk else f"{mod}/{art}"
                        cp_sc = None
                        if cp_key in cp_blk and iface_raw in cp_blk[cp_key] and clf_key in cp_blk[cp_key][iface_raw]:
                            cp_sc = float(cp_blk[cp_key][iface_raw][clf_key]["macro_f1"])
                        rec = _make_cell(
                            "sleep", ds, para, dec, "sleep5", prot, iface, "macro_f1_fixed5",
                            unit, sp, art, snr, mod, c_sc, n_sc, float(met["macro_f1"]),
                            frozen_noisy_score=fn_sc, clean_pres_score=cp_sc,
                        )
                        k = _cell_key(rec)
                        if k not in store:
                            store[k] = rec
                            added += 1
                    sm = iblk.get("signal_metrics")
                    if isinstance(sm, dict) and iface_raw == "generic":
                        sig_rows.append({
                            "task": "sleep", "dataset": ds, "paradigm": para, "split": sp,
                            "artifact": art, "snr_db": snr, "model": mod,
                            "measurement_domain": "sleep_decoder_100hz", "signal_sfreq_hz": 100.0, **sm,
                        })
    return added


def load_mi_phase2_shards(run_dir: Path, allow_partial: bool, store: Dict[tuple, Dict[str, object]], sig_rows: List[dict]) -> int:
    added = 0
    for sp_file in sorted((run_dir / "shards").glob("*/*/*.json")):
        d = json.loads(sp_file.read_text(encoding="utf-8"))
        if d.get("status") != "complete" and not allow_partial:
            raise RuntimeError(f"Incomplete mi_extended shard: {sp_file}")
        if d.get("status") != "complete":
            continue
        ds, para, sp = d["dataset"], d["paradigm"], d["split"]
        clean_blk = d.get("clean", {})
        cp_blk = d.get("clean_preservation", {})
        for ck, cdata in d.get("conditions", {}).items():
            art = cdata["noise_type"]
            snr = float(cdata["snr_db"])
            noisy_blk = cdata.get("noisy", {})
            for mod, mdata in cdata.get("methods", {}).items():
                if not isinstance(mdata, dict) or "metrics" not in mdata:
                    continue
                for clf_key, met in mdata["metrics"].items():
                    prot, _, dec = clf_key.split("/")
                    c_sc = float(clean_blk[clf_key]["balanced_accuracy"])
                    n_sc = float(noisy_blk[clf_key]["balanced_accuracy"])
                    fn_sc = float(noisy_blk[f"frozen_clean/none/{dec}"]["balanced_accuracy"])
                    cp_key = f"{mod}/all" if f"{mod}/all" in cp_blk else f"{mod}/{art}"
                    cp_sc = float(cp_blk[cp_key][clf_key]["balanced_accuracy"]) if cp_key in cp_blk and clf_key in cp_blk[cp_key] else None
                    rec = _make_cell(
                        "mi", ds, para, dec, "MI", prot, "native", "balanced_accuracy",
                        sp, sp, art, snr, mod, c_sc, n_sc, float(met["balanced_accuracy"]),
                        frozen_noisy_score=fn_sc, clean_pres_score=cp_sc,
                    )
                    k = _cell_key(rec)
                    if k not in store:
                        store[k] = rec
                        added += 1
                sm = mdata.get("signal_metrics")
                if isinstance(sm, dict):
                    sig_rows.append({
                        "task": "mi", "dataset": ds, "paradigm": para, "split": sp,
                        "artifact": art, "snr_db": snr, "model": mod,
                        "measurement_domain": "mi_native_256hz", "signal_sfreq_hz": 256.0, **sm,
                    })
    return added


def load_ssvep_phase2_shards(run_dir: Path, allow_partial: bool, store: Dict[tuple, Dict[str, object]], sig_rows: List[dict]) -> int:
    added = 0
    for sp_file in sorted((run_dir / "shards").glob("*/*.json")):
        d = json.loads(sp_file.read_text(encoding="utf-8"))
        if d.get("status") != "complete" and not allow_partial:
            raise RuntimeError(f"Incomplete ssvep_full shard: {sp_file}")
        if d.get("status") != "complete":
            continue
        ds, para, sp = d["dataset"], d["paradigm"], d["split"]
        clean_blk = d.get("clean", {})
        cp_blk = d.get("clean_preservation", {})
        for ck, cdata in d.get("conditions", {}).items():
            art = cdata["noise_type"]
            snr = float(cdata["snr_db"])
            noisy_blk = cdata.get("noisy", {})
            for mod, mdata in cdata.get("methods", {}).items():
                if not isinstance(mdata, dict) or "metrics" not in mdata:
                    continue
                for clf_key, met in mdata["metrics"].items():
                    prot, den_tag, dec = clf_key.split("/")
                    if prot == "denoiser_aware" and den_tag != mod:
                        continue
                    c_sc = float(clean_blk[clf_key]["balanced_accuracy"])
                    n_sc = float(noisy_blk[clf_key]["balanced_accuracy"])
                    fn_sc = float(noisy_blk[f"frozen_clean/none/{dec}"]["balanced_accuracy"])
                    cp_key = f"{mod}/all" if f"{mod}/all" in cp_blk else f"{mod}/{art}"
                    cp_sc = float(cp_blk[cp_key][clf_key]["balanced_accuracy"]) if cp_key in cp_blk and clf_key in cp_blk[cp_key] else None
                    rec = _make_cell(
                        "ssvep", ds, para, dec, "SSVEP40", prot, "native", "balanced_accuracy",
                        sp, sp, art, snr, mod, c_sc, n_sc, float(met["balanced_accuracy"]),
                        frozen_noisy_score=fn_sc, clean_pres_score=cp_sc,
                    )
                    k = _cell_key(rec)
                    if k not in store:
                        store[k] = rec
                        added += 1
                sm = mdata.get("signal_metrics")
                if isinstance(sm, dict):
                    sig_rows.append({
                        "task": "ssvep", "dataset": ds, "paradigm": para, "split": sp,
                        "artifact": art, "snr_db": snr, "model": mod,
                        "measurement_domain": "ssvep_native_256hz", "signal_sfreq_hz": 256.0, **sm,
                    })
    return added


def load_deap_phase2_shards(run_dir: Path, allow_partial: bool, store: Dict[tuple, Dict[str, object]], sig_rows: List[dict]) -> int:
    dec_map = {"TS": "TSception", "DC": "DeepConvNet"}
    prot_map = {"FC": "frozen_clean", "NA": "noise_augmented"}
    added = 0
    for sp_file in sorted((run_dir / "shards").glob("sub*.json")):
        d = json.loads(sp_file.read_text(encoding="utf-8"))
        if d.get("status") != "complete" and not allow_partial:
            raise RuntimeError(f"Incomplete deap_5model shard: {sp_file}")
        if d.get("status") != "complete":
            continue
        sub = str(int(d["subject"]))
        snrs = [float(s) for s in d.get("snrs", ELEVEN_SNRS)]
        arms = d.get("arms", {})

        # Signal metrics
        for sig_key, sm in d.get("signal", {}).items():
            if "/" not in sig_key:
                continue
            mod, cond_tag = sig_key.split("/", 1)
            art, snr_s = cond_tag.rsplit("_", 1)
            sig_rows.append({
                "task": "emotion", "dataset": "DEAP", "paradigm": "subject_dependent_trial_cv",
                "split": f"sub{int(sub):02d}", "artifact": art, "snr_db": float(snr_s.replace("dB", "")),
                "model": mod, "measurement_domain": "deap_continuous_128hz", "signal_sfreq_hz": 128.0, **sm,
            })

        # Average over 3 paired seeds within (subject, family)
        buckets: Dict[tuple, List[Dict[str, Optional[float]]]] = defaultdict(list)
        for fam in ("V_TS", "A_TS", "V_DC", "A_DC"):
            ep, short = fam.split("_", 1)
            dec = dec_map[short]
            for seed_id in (1104, 1105, 1106):
                fc_tag = f"{fam}/seed{seed_id}/FC"
                if fc_tag not in arms:
                    continue
                fc_met = arms[fc_tag]
                for arm_name in ("FC", "NA", "DA_ResCNN", "DA_CT_DCENet"):
                    tag = f"{fam}/seed{seed_id}/{arm_name}"
                    if tag not in arms:
                        continue
                    met = arms[tag]
                    c_sc = float(met["clean"]["macro_f1"])
                    if arm_name in prot_map:
                        prot = prot_map[arm_name]
                        models = ("BandpassNotch", "ASR", "ICA_ICLabel", "ResCNN", "CT_DCENet", "Identity")
                    else:
                        prot = "denoiser_aware"
                        models = (arm_name[3:],)
                    for mod in models:
                        for art in ARTIFACTS:
                            for snr in snrs:
                                ck = f"{art}_{snr:.1f}dB"
                                tk = f"test/{mod}/{ck}"
                                nk = f"test/Identity/{ck}"
                                if tk not in met or nk not in met or nk not in fc_met:
                                    continue
                                cp_key = f"clean_processed/{mod}/all" if mod in ("BandpassNotch", "ASR", "ICA_ICLabel") else f"clean_processed/{mod}/{art}"
                                cp_sc = float(met[cp_key]["macro_f1"]) if cp_key in met else (c_sc if mod == "Identity" else None)
                                bkey = (dec, ep, prot, art, round(snr, 3), mod)
                                buckets[bkey].append({
                                    "c": c_sc,
                                    "n": float(met[nk]["macro_f1"]),
                                    "fn": float(fc_met[nk]["macro_f1"]),
                                    "y": float(met[tk]["macro_f1"]),
                                    "cp": cp_sc,
                                })

        for (dec, ep, prot, art, snr, mod), vals in buckets.items():
            if len(vals) < 3:
                continue
            cp_list = [v["cp"] for v in vals if v["cp"] is not None]
            rec = _make_cell(
                "emotion", "DEAP", "subject_dependent_trial_cv", dec, ep, prot,
                "locked_development_alpha", "macro_f1_fixed2", sub, sub, art, snr, mod,
                clean_score=float(np.mean([v["c"] for v in vals])),
                noisy_score=float(np.mean([v["n"] for v in vals])),
                system_score=float(np.mean([v["y"] for v in vals])),
                frozen_noisy_score=float(np.mean([v["fn"] for v in vals])),
                clean_pres_score=float(np.mean(cp_list)) if len(cp_list) == len(vals) else None,
            )
            k = _cell_key(rec)
            if k not in store:
                store[k] = rec
                added += 1
    return added


def summarize_suite(
    cells: Iterable[Dict[str, object]],
    suite_name: str,
    snr_filter: Optional[Sequence[float]],
    snr_grid_label: str,
    n_resamples: int = 5000,
    seed: int = 20261102,
    require_full_snr_coverage: bool = True,
) -> List[Dict[str, object]]:
    """Aggregate cell rows to independent units, then summarize & rank within each stratum."""
    snr_set = None if snr_filter is None else {round(float(s), 3) for s in snr_filter}
    # Group cells -> unit -> average across (split directions, artifacts, snrs) within unit
    # stratum -> model -> unit -> list of cells
    by_unit: Dict[tuple, List[Dict[str, object]]] = defaultdict(list)
    for rec in cells:
        if snr_set is not None and round(float(rec["snr_db"]), 3) not in snr_set:
            continue
        st = (
            rec["task"], rec["dataset"], rec["paradigm"], rec["decoder"],
            rec["endpoint"], rec["protocol"], rec["interface"], rec["metric"],
        )
        by_unit[(st, rec["model"], rec["unit"])].append(rec)

    stratum_model_units: Dict[tuple, Dict[str, List[Dict[str, Optional[float]]]]] = defaultdict(lambda: defaultdict(list))
    stratum_model_snrs: Dict[tuple, Dict[str, set]] = defaultdict(lambda: defaultdict(set))

    for (st, mod, unit), urows in sorted(by_unit.items()):
        snrs_seen = {round(float(r["snr_db"]), 3) for r in urows}
        if snr_set is not None and require_full_snr_coverage and not snr_set.issubset(snrs_seen):
            continue
        stratum_model_snrs[st][mod].update(snrs_seen)

        def _m(col: str) -> Optional[float]:
            vals = [float(x[col]) for x in urows if x.get(col) is not None]
            return float(np.mean(vals)) if vals else None

        stratum_model_units[st][mod].append({
            "unit": unit,
            "clean_score": _m("clean_score"),
            "noisy_score": _m("noisy_score"),
            "system_score": _m("system_score"),
            "corruption_loss": _m("corruption_loss"),
            "plugin_gain": _m("plugin_gain"),
            "system_gain_vs_frozen": _m("system_gain_vs_frozen"),
            "clean_preservation_gain": _m("clean_preservation_gain"),
            "remaining_gap": _m("remaining_gap"),
        })

    out_rows: List[Dict[str, object]] = []
    for st, mod_map in sorted(stratum_model_units.items()):
        task, ds, para, dec, ep, prot, iface, metric = st
        # Require same unit count as Identity (or modal unit count) within stratum to prevent partial models
        counts = [len(u) for u in mod_map.values()]
        if not counts:
            continue
        max_units = max(counts)
        s_rows = []
        p_vals: List[Optional[float]] = []

        for mod, units in sorted(mod_map.items()):
            if len(units) < max_units:
                continue
            sys_s = summarize_unit_metric([u["system_score"] for u in units], n_resamples=n_resamples, seed=seed)
            clean_s = summarize_unit_metric([u["clean_score"] for u in units], n_resamples=n_resamples, seed=seed)
            noisy_s = summarize_unit_metric([u["noisy_score"] for u in units], n_resamples=n_resamples, seed=seed)
            loss_s = summarize_unit_metric([u["corruption_loss"] for u in units], n_resamples=n_resamples, seed=seed)
            pg_s = paired_wilcoxon([u["plugin_gain"] for u in units if u["plugin_gain"] is not None], min_units=6, n_resamples=n_resamples, seed=seed)
            sg_vals = [u["system_gain_vs_frozen"] for u in units if u["system_gain_vs_frozen"] is not None]
            sg_s = summarize_unit_metric(sg_vals, n_resamples=n_resamples, seed=seed) if sg_vals else {"mean": None, "ci_low": None, "ci_high": None}
            cp_vals = [u["clean_preservation_gain"] for u in units if u["clean_preservation_gain"] is not None]
            cp_s = summarize_unit_metric(cp_vals, n_resamples=n_resamples, seed=seed) if cp_vals else {"mean": None, "ci_low": None, "ci_high": None}
            gap_s = summarize_unit_metric([u["remaining_gap"] for u in units], n_resamples=n_resamples, seed=seed)

            loss_mean = loss_s["mean"]
            pg_mean = pg_s["mean"]
            rec_frac = (pg_mean / loss_mean) if (loss_mean is not None and np.isfinite(loss_mean) and loss_mean > 0.01) else None

            row = {
                "suite": suite_name,
                "task": task,
                "dataset": ds,
                "paradigm": para,
                "decoder": dec,
                "endpoint": ep,
                "protocol": prot,
                "interface": iface,
                "metric": metric,
                "snr_grid": snr_grid_label,
                "model": mod,
                "n_units": sys_s["n_units"],
                "clean_score": clean_s["mean"],
                "clean_score_ci_low": clean_s["ci_low"],
                "clean_score_ci_high": clean_s["ci_high"],
                "noisy_score": noisy_s["mean"],
                "noisy_score_ci_low": noisy_s["ci_low"],
                "noisy_score_ci_high": noisy_s["ci_high"],
                "system_score": sys_s["mean"],
                "system_score_ci_low": sys_s["ci_low"],
                "system_score_ci_high": sys_s["ci_high"],
                "corruption_loss": loss_mean,
                "plugin_gain": pg_mean,
                "plugin_gain_ci_low": pg_s["ci_low"],
                "plugin_gain_ci_high": pg_s["ci_high"],
                "plugin_gain_p_wilcoxon": None if mod == "Identity" else pg_s["p_value"],
                "plugin_gain_q_holm": None,
                "negative_gain_unit_fraction": pg_s["negative_unit_fraction"],
                "system_gain_vs_frozen": sg_s["mean"],
                "system_gain_vs_frozen_ci_low": sg_s["ci_low"],
                "system_gain_vs_frozen_ci_high": sg_s["ci_high"],
                "clean_preservation_gain": cp_s["mean"],
                "clean_preservation_ci_low": cp_s["ci_low"],
                "clean_preservation_ci_high": cp_s["ci_high"],
                "remaining_gap": gap_s["mean"],
                "recovery_fraction": rec_frac,
            }
            s_rows.append(row)
            p_vals.append(None if mod == "Identity" else pg_s["p_value"])

        q_vals = holm_bonferroni(p_vals)
        for row, qv in zip(s_rows, q_vals):
            row["plugin_gain_q_holm"] = qv

        ordered = sorted(s_rows, key=lambda r: float(r["system_score"]), reverse=True)
        if len(ordered) < 2:
            continue
        for rank, row in enumerate(ordered, start=1):
            row["rank_system_score"] = rank
        out_rows.extend(ordered)
    return out_rows


def summarize_stress_tests(run_dir: Path, allow_partial: bool, n_resamples: int = 5000, seed: int = 20261102) -> List[Dict[str, object]]:
    """Aggregate Batch 2.4a stress tests (composite EOG+EMG & oracle mismatch)."""
    shards_dir = run_dir / "shards"
    if not shards_dir.is_dir():
        return []
    # group -> method -> unit -> list of (clean, noisy, sys)
    unit_buckets: Dict[tuple, List[Tuple[float, float, float]]] = defaultdict(list)

    for sp_file in sorted(shards_dir.glob("*/*/*.json")):
        d = json.loads(sp_file.read_text(encoding="utf-8"))
        if d.get("status") != "complete" and not allow_partial:
            raise RuntimeError(f"Incomplete stress shard: {sp_file}")
        if d.get("status") != "complete":
            continue
        task, ds, para, sp = d["task"], _norm_dataset(d["dataset"]), d["paradigm"], d["split"]
        clean_blk = d.get("clean", {})
        for sc_name, sc_map in d.get("scenarios", {}).items():
            for snr_tag, entry in sc_map.items():
                noisy_blk = entry.get("noisy", {})
                for method_name, mdata in entry.get("methods", {}).items():
                    for dec_prot, val in mdata.get("metrics", {}).items():
                        dec, prot = dec_prot.split("/", 1)
                        c_sc = float(clean_blk[dec_prot])
                        n_sc = float(noisy_blk[dec_prot])
                        y_sc = float(val)
                        gkey = (task, ds, para, dec, prot, sc_name, method_name, sp)
                        unit_buckets[gkey].append((c_sc, n_sc, y_sc))

    stratum_map: Dict[tuple, Dict[str, List[Dict[str, float]]]] = defaultdict(lambda: defaultdict(list))
    for (task, ds, para, dec, prot, sc_name, method_name, unit), vals in sorted(unit_buckets.items()):
        c_m = float(np.mean([v[0] for v in vals]))
        n_m = float(np.mean([v[1] for v in vals]))
        y_m = float(np.mean([v[2] for v in vals]))
        stratum_map[(task, ds, para, dec, prot, sc_name)][method_name].append({
            "unit": unit, "clean": c_m, "noisy": n_m, "sys": y_m, "gain": y_m - n_m,
        })

    rows: List[Dict[str, object]] = []
    for (task, ds, para, dec, prot, sc_name), mmap in sorted(stratum_map.items()):
        s_rows = []
        p_vals = []
        for method_name, units in sorted(mmap.items()):
            sys_s = summarize_unit_metric([u["sys"] for u in units], n_resamples=n_resamples, seed=seed)
            c_s = summarize_unit_metric([u["clean"] for u in units], n_resamples=n_resamples, seed=seed)
            n_s = summarize_unit_metric([u["noisy"] for u in units], n_resamples=n_resamples, seed=seed)
            pg_s = paired_wilcoxon([u["gain"] for u in units], min_units=6, n_resamples=n_resamples, seed=seed)
            row = {
                "task": task, "dataset": ds, "paradigm": para, "decoder": dec,
                "protocol": prot, "scenario": sc_name, "method": method_name,
                "n_units": sys_s["n_units"],
                "clean_score": c_s["mean"], "noisy_score": n_s["mean"],
                "system_score": sys_s["mean"], "system_score_ci_low": sys_s["ci_low"], "system_score_ci_high": sys_s["ci_high"],
                "plugin_gain": pg_s["mean"], "plugin_gain_ci_low": pg_s["ci_low"], "plugin_gain_ci_high": pg_s["ci_high"],
                "plugin_gain_p_wilcoxon": None if method_name == "Identity" else pg_s["p_value"],
                "plugin_gain_q_holm": None,
                "negative_gain_unit_fraction": pg_s["negative_unit_fraction"],
            }
            s_rows.append(row)
            p_vals.append(None if method_name == "Identity" else pg_s["p_value"])
        for row, qv in zip(s_rows, holm_bonferroni(p_vals)):
            row["plugin_gain_q_holm"] = qv
        ordered = sorted(s_rows, key=lambda r: float(r["system_score"]), reverse=True)
        for rk, row in enumerate(ordered, start=1):
            row["rank"] = rk
        rows.extend(ordered)
    return rows


def summarize_signal(r3_dir: Path, extra_sig_rows: List[dict]) -> List[Dict[str, object]]:
    """Aggregate Layer-1 same-domain signal quality metrics across R3 + Phase 2."""
    # Group by (task, dataset, measurement_domain, signal_sfreq_hz, artifact, snr_db, model) -> also 'ALL' across artifacts
    buckets: Dict[tuple, List[Dict[str, float]]] = defaultdict(list)

    def _add_sig(task, ds, dom, sfreq, art, snr, mod, sm):
        buckets[(task, _norm_dataset(ds), dom, round(float(sfreq), 1), art, round(float(snr), 1), mod)].append(sm)
        buckets[(task, _norm_dataset(ds), dom, round(float(sfreq), 1), "ALL", round(float(snr), 1), mod)].append(sm)

    sc_fp = r3_dir / "signal_cells.json"
    if sc_fp.is_file():
        for item in json.loads(sc_fp.read_text(encoding="utf-8")):
            if item.get("aggregation_eligible") is False:
                continue
            _add_sig(
                item["task"], item["dataset"], item["measurement_domain"], item["signal_sfreq_hz"],
                item["artifact"], item["snr_db"], item["model"], item["signal_metrics"],
            )

    for r in extra_sig_rows:
        sm = {k: float(r[k]) for k in ("RRMSE", "CC", "SNR_in", "SNR_out", "SNR_improvement", "PSD_delta", "PSD_theta", "PSD_alpha", "PSD_beta", "PSD_low_gamma") if k in r}
        _add_sig(r["task"], r["dataset"], r["measurement_domain"], r["signal_sfreq_hz"], r["artifact"], r["snr_db"], r["model"], sm)

    # Emit ALL-artifact per-(task, dataset, dom, model) mean over common SNR grids plus per-SNR rows
    metric_keys = ("RRMSE", "CC", "SNR_in", "SNR_out", "SNR_improvement", "PSD_delta", "PSD_theta", "PSD_alpha", "PSD_beta", "PSD_low_gamma")
    rows: List[Dict[str, object]] = []
    for (task, ds, dom, sfreq, art, snr, mod), sms in sorted(buckets.items()):
        rec: Dict[str, object] = {
            "task": task, "dataset": ds, "measurement_domain": dom, "signal_sfreq_hz": sfreq,
            "artifact": art, "snr_db": snr, "model": mod, "n_cells": len(sms),
        }
        for mk in metric_keys:
            vals = [float(s[mk]) for s in sms if mk in s and np.isfinite(float(s[mk]))]
            rec[f"{mk}_mean"] = float(np.mean(vals)) if vals else None
            rec[f"{mk}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(rec)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-root", type=Path, default=Path("/data2/ylhan2026/09_Benchmark_EEGDenoise"))
    p.add_argument("--phase2-dir", type=Path, default=Path("/data2/ylhan2026/MTB-EEG/runs/phase2"))
    p.add_argument("--output-dir", type=Path, default=Path("/data2/ylhan2026/MTB-EEG/leaderboard"))
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--bootstrap-resamples", type=int, default=5000)
    args = p.parse_args()

    r3_dir = args.legacy_root / "experiments" / "benchmark_snr_m7_p2_20261105" / "corrected_report_r3_20261110"
    cell_store: Dict[tuple, Dict[str, object]] = {}
    sig_extra: List[dict] = []

    n_r3 = load_r3_cells(r3_dir, cell_store)
    n_mi5 = _ingest_mi_plus5(args.legacy_root, cell_store)
    n_sl5 = _ingest_sleep_plus5(args.legacy_root, cell_store)
    n_dp5 = _ingest_deap_legacy_plus5(args.legacy_root, cell_store)

    n_p2_sl = load_sleep_phase2_shards(args.phase2_dir / "sleep_extended", args.allow_partial, cell_store, sig_extra) if (args.phase2_dir / "sleep_extended" / "shards").is_dir() else 0
    n_p2_mi = load_mi_phase2_shards(args.phase2_dir / "mi_extended", args.allow_partial, cell_store, sig_extra) if (args.phase2_dir / "mi_extended" / "shards").is_dir() else 0
    n_p2_ss = load_ssvep_phase2_shards(args.phase2_dir / "ssvep_full", args.allow_partial, cell_store, sig_extra) if (args.phase2_dir / "ssvep_full" / "shards").is_dir() else 0
    n_p2_dp = load_deap_phase2_shards(args.phase2_dir / "deap_5model", args.allow_partial, cell_store, sig_extra) if (args.phase2_dir / "deap_5model" / "shards").is_dir() else 0
    n_wb_mi = load_mi_phase2_shards(args.phase2_dir / "wavelet_plus5" / "mi", args.allow_partial, cell_store, sig_extra) if (args.phase2_dir / "wavelet_plus5" / "mi" / "shards").is_dir() else 0
    n_wb_sl = load_sleep_phase2_shards(args.phase2_dir / "wavelet_plus5" / "sleep", args.allow_partial, cell_store, sig_extra) if (args.phase2_dir / "wavelet_plus5" / "sleep" / "shards").is_dir() else 0

    print(
        f"[AGG] cells loaded: R3={n_r3}, legacy+5(MI={n_mi5}, Sleep={n_sl5}, DEAP={n_dp5}), "
        f"Phase2(Sleep={n_p2_sl}, MI={n_p2_mi}, SSVEP={n_p2_ss}, DEAP={n_p2_dp}, WB+5={n_wb_mi + n_wb_sl}), total={len(cell_store)}",
        flush=True,
    )

    all_cells = list(cell_store.values())
    # 1. Standard Full-Curve Leaderboard: 10-SNR (-7..+2 dB) across MI/Sleep/DEAP/SSVEP + 11-SNR (-7..+5 dB) where available
    std_10 = summarize_suite(all_cells, "full_10snr_m7_p2", TEN_SNRS, "-7..+2dB (10)", args.bootstrap_resamples)
    std_11 = summarize_suite(all_cells, "full_11snr_m7_p5", ELEVEN_SNRS, "-7..+5dB (11)", args.bootstrap_resamples)
    std_rows = std_10 + std_11
    _write_csv(args.output_dir / "standard_results_v1.csv", std_rows, SUMMARY_FIELDS)

    # 2. Core-3-SNR 16-Model Leaderboard (-5, 0, +5 dB) head-to-head
    core3_rows = summarize_suite(all_cells, "core_3snr_m5_0_p5", CORE_3SNRS, "-5,0,+5dB (3)", args.bootstrap_resamples)
    _write_csv(args.output_dir / "core3snr_results_v1.csv", core3_rows, SUMMARY_FIELDS)

    # 3. Stress Tests
    stress_rows = summarize_stress_tests(args.phase2_dir / "stress_tests", args.allow_partial, args.bootstrap_resamples) if (args.phase2_dir / "stress_tests" / "shards").is_dir() else []
    if stress_rows:
        _write_csv(args.output_dir / "stress_test_results_v1.csv", stress_rows)

    # 4. Signal Fidelity & Per-SNR Curves
    sig_summary = summarize_signal(r3_dir, sig_extra)
    _write_csv(args.output_dir / "signal_results_v1.csv", sig_summary)

    # Per-SNR unit-averaged table for Fig 3 dose-response curves
    snr_buckets: Dict[tuple, List[Tuple[float, float, float]]] = defaultdict(list)
    for rec in all_cells:
        if rec["protocol"] != "frozen_clean":
            continue
        if rec["interface"] not in ("native", "generic", "locked_development_alpha"):
            continue
        snr_buckets[(rec["task"], rec["dataset"], rec["paradigm"], rec["decoder"], rec["interface"], round(float(rec["snr_db"]), 1), rec["model"], rec["unit"])].append(
            (float(rec["clean_score"]), float(rec["noisy_score"]), float(rec["system_score"]))
        )
    snr_stratum: Dict[tuple, List[Tuple[float, float, float]]] = defaultdict(list)
    for (task, ds, para, dec, iface, snr, mod, _unit), vals in snr_buckets.items():
        snr_stratum[(task, ds, para, dec, iface, snr, mod)].append(
            (float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals])), float(np.mean([v[2] for v in vals])))
        )
    per_snr_rows = []
    for (task, ds, para, dec, iface, snr, mod), uvals in sorted(snr_stratum.items()):
        c_arr = [u[0] for u in uvals]
        n_arr = [u[1] for u in uvals]
        s_arr = [u[2] for u in uvals]
        per_snr_rows.append({
            "task": task, "dataset": ds, "paradigm": para, "decoder": dec, "protocol": "frozen_clean",
            "interface": iface, "snr_db": snr, "model": mod, "n_units": len(uvals),
            "clean_score": float(np.mean(c_arr)), "noisy_score": float(np.mean(n_arr)),
            "system_score": float(np.mean(s_arr)), "plugin_gain": float(np.mean([s - n for s, n in zip(s_arr, n_arr)])),
        })
    _write_csv(args.output_dir / "per_snr_results_v1.csv", per_snr_rows)

    # 5. Markdown Leaderboard & IEEE Booktabs LaTeX Tables
    md_parts = []
    tex_parts = []
    if std_10:
        md_parts.append("# MTB-EEG v1.0 Full-Curve Leaderboard (-7..+2 dB, 10 SNRs)\n\n" + render_markdown_leaderboard(std_10))
        tex_parts.append(
            render_latex_table(
                [r for r in std_10 if r.get("protocol") == "frozen_clean"],
                caption="MTB-EEG v1.0 Full-Curve Plug-and-Play (P1) Downstream Denoising Performance (-7 to +2 dB)",
                label="tab:mtb_eeg_p1_full",
            )
        )
    if core3_rows:
        md_parts.append("\n# MTB-EEG v1.0 16-Model Core-SNR Head-to-Head (-5, 0, +5 dB)\n\n" + render_markdown_leaderboard(core3_rows))
        tex_parts.append(
            render_latex_table(
                [r for r in core3_rows if r.get("protocol") == "frozen_clean"],
                caption="MTB-EEG v1.0 16-Model Head-to-Head Comparison at Core SNRs (-5, 0, +5 dB, P1)",
                label="tab:mtb_eeg_core3_16model",
            )
        )
    (args.output_dir / "leaderboard_v1.md").write_text("\n\n".join(md_parts), encoding="utf-8")
    (args.output_dir / "latex_tables_v1.tex").write_text("\n\n".join(tex_parts), encoding="utf-8")

    print(
        f"[AGG DONE] std_10={len(std_10)}, std_11={len(std_11)}, core3={len(core3_rows)}, "
        f"stress={len(stress_rows)}, signal={len(sig_summary)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
