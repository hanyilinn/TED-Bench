"""Unified evaluation engine for MTB-EEG (Quick Track & extensible Full Track)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from mtb_eeg.config import MTBConfig, load_protocol
from mtb_eeg.denoiser.base import BaseDenoiser
from mtb_eeg.metrics.efficiency import profile_denoiser
from mtb_eeg.metrics.signal import compute_all_signal_metrics
from mtb_eeg.metrics.stats import holm_bonferroni, paired_wilcoxon, summarize_unit_metric
from mtb_eeg.metrics.utility import compute_effects
from mtb_eeg.tasks.base import SplitBundle, TaskAdapter


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_split(
    bundle: SplitBundle,
    denoisers: Sequence[BaseDenoiser],
    artifacts: Sequence[str] = ("EOG", "EMG", "ECG", "motion"),
    snr_db: Sequence[float] = (-5.0, 0.0, 5.0),
    compute_signal: bool = True,
    compute_clean_preservation: bool = True,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Evaluate one or more denoisers on a single loaded ``SplitBundle``."""
    if bundle.corrupt_fn is None:
        raise ValueError(f"SplitBundle {bundle.split_id} has no corrupt_fn")

    # 1. Clean baseline per (decoder, protocol)
    clean_scores: Dict[Tuple[str, str], float] = {}
    for (decoder, protocol), eval_fn in bundle.evaluators.items():
        clean_scores[(decoder, protocol)] = float(eval_fn(bundle.X_clean))

    # 2. Optional train-only calibration for calibration-requiring denoisers (e.g. ASR)
    applicable_denoisers: List[BaseDenoiser] = []
    for den in denoisers:
        if den.spatial == "multi_channel" and bundle.X_clean.shape[1] < 2:
            continue
        if den.requires_calibration:
            if bundle.X_calibration is None:
                continue
            den.fit_calibration(bundle.X_calibration, sfreq=bundle.sfreq, channel_names=bundle.channel_names)
        applicable_denoisers.append(den)

    # 3. Clean preservation: clean -> denoiser -> decoder (per artifact for oracle denoisers, once for blind)
    clean_pres_scores: Dict[Tuple[str, str, str, str], float] = {}
    if compute_clean_preservation:
        for den in applicable_denoisers:
            if den.mode == "blind":
                z_clean = den(
                    bundle.X_clean,
                    sfreq=bundle.sfreq,
                    artifact_type=None,
                    channel_names=bundle.channel_names,
                    task=bundle.task,
                )
                for (decoder, protocol), eval_fn in bundle.evaluators.items():
                    sc = float(eval_fn(z_clean))
                    for art in artifacts:
                        clean_pres_scores[(den.name, art, decoder, protocol)] = sc
            else:
                for art in artifacts:
                    z_clean = den(
                        bundle.X_clean,
                        sfreq=bundle.sfreq,
                        artifact_type=art,
                        channel_names=bundle.channel_names,
                        task=bundle.task,
                    )
                    for (decoder, protocol), eval_fn in bundle.evaluators.items():
                        clean_pres_scores[(den.name, art, decoder, protocol)] = float(eval_fn(z_clean))

    # 4. Evaluate every (artifact, snr_db) condition
    task_rows: List[Dict[str, object]] = []
    signal_rows: List[Dict[str, object]] = []

    for art in artifacts:
        for snr in snr_db:
            X_noisy = bundle.corrupt_fn(art, float(snr))
            noisy_scores: Dict[Tuple[str, str], float] = {
                (dec, prot): float(fn(X_noisy)) for (dec, prot), fn in bundle.evaluators.items()
            }

            for den in applicable_denoisers:
                X_den = den(
                    X_noisy,
                    sfreq=bundle.sfreq,
                    artifact_type=art if den.mode == "oracle_artifact" else None,
                    channel_names=bundle.channel_names,
                    task=bundle.task,
                )
                if compute_signal:
                    smet = compute_all_signal_metrics(
                        X_noisy, X_den, bundle.X_clean, sfreq=bundle.sfreq, measurement_domain=bundle.measurement_domain
                    )
                    signal_rows.append(
                        {
                            "task": bundle.task,
                            "dataset": bundle.dataset,
                            "paradigm": bundle.paradigm,
                            "split": bundle.split_id,
                            "unit": bundle.unit_id,
                            "interface": bundle.interface,
                            "model": den.name,
                            "model_mode": den.mode,
                            "artifact": art,
                            "nominal_snr_db": float(snr),
                            **smet,
                        }
                    )

                for (decoder, protocol), eval_fn in bundle.evaluators.items():
                    proc_score = float(eval_fn(X_den))
                    frozen_noisy = noisy_scores.get((decoder, "frozen_clean"))
                    proc_clean = clean_pres_scores.get((den.name, art, decoder, protocol))
                    eff = compute_effects(
                        clean=clean_scores[(decoder, protocol)],
                        noisy=noisy_scores[(decoder, protocol)],
                        processed=proc_score,
                        frozen_noisy=frozen_noisy,
                        processed_clean=proc_clean,
                    )
                    task_rows.append(
                        {
                            "task": bundle.task,
                            "dataset": bundle.dataset,
                            "paradigm": bundle.paradigm,
                            "split": bundle.split_id,
                            "unit": bundle.unit_id,
                            "decoder": decoder,
                            "endpoint": bundle.endpoint,
                            "protocol": protocol,
                            "interface": bundle.interface,
                            "metric": bundle.metric,
                            "model": den.name,
                            "model_mode": den.mode,
                            "artifact": art,
                            "snr_db": float(snr),
                            "synthetic": bool(bundle.metadata.get("synthetic", False)),
                            **eff,
                        }
                    )

    return task_rows, signal_rows


def aggregate_task_rows(
    cell_rows: Sequence[Dict[str, object]],
    n_resamples: int = 5000,
    seed: int = 20261102,
    min_units: int = 6,
) -> List[Dict[str, object]]:
    """Aggregate cell-level rows to unit-level means, then compute bootstrap CI + Wilcoxon + Holm."""
    # Step 1: average conditions within each (stratum, model, unit)
    unit_buckets: Dict[tuple, List[Dict[str, object]]] = {}
    for r in cell_rows:
        stratum = (
            r["task"],
            r["dataset"],
            r["paradigm"],
            r["decoder"],
            r["endpoint"],
            r["protocol"],
            r["interface"],
            r["metric"],
        )
        key = (stratum, r["model"], r["unit"])
        unit_buckets.setdefault(key, []).append(r)

    stratum_model_units: Dict[tuple, Dict[str, List[Dict[str, float]]]] = {}
    for (stratum, model, unit), rows in sorted(unit_buckets.items()):
        def _mean_col(col: str) -> Optional[float]:
            vals = [float(x[col]) for x in rows if x.get(col) is not None]
            return float(np.mean(vals)) if vals else None

        unit_rec = {
            "unit": unit,
            "clean_score": _mean_col("clean_score"),
            "noisy_score": _mean_col("noisy_score"),
            "system_score": _mean_col("system_score"),
            "corruption_loss": _mean_col("corruption_loss"),
            "plugin_gain": _mean_col("plugin_gain"),
            "system_gain_vs_frozen": _mean_col("system_gain_vs_frozen"),
            "clean_preservation_gain": _mean_col("clean_preservation_gain"),
            "remaining_gap": _mean_col("remaining_gap"),
        }
        stratum_model_units.setdefault(stratum, {}).setdefault(model, []).append(unit_rec)

    # Step 2: compute per-(stratum, model) summary + Holm-adjusted p-values within each stratum
    summary_rows: List[Dict[str, object]] = []
    for stratum, model_map in sorted(stratum_model_units.items()):
        task, dataset, paradigm, decoder, endpoint, protocol, interface, metric = stratum
        stratum_rows = []
        p_vals: List[Optional[float]] = []

        for model, units in sorted(model_map.items()):
            sys_s = summarize_unit_metric([u["system_score"] for u in units], n_resamples=n_resamples, seed=seed)
            clean_s = summarize_unit_metric([u["clean_score"] for u in units], n_resamples=n_resamples, seed=seed)
            noisy_s = summarize_unit_metric([u["noisy_score"] for u in units], n_resamples=n_resamples, seed=seed)
            loss_s = summarize_unit_metric([u["corruption_loss"] for u in units], n_resamples=n_resamples, seed=seed)
            pg_s = paired_wilcoxon(
                [u["plugin_gain"] for u in units if u["plugin_gain"] is not None],
                min_units=min_units,
                n_resamples=n_resamples,
                seed=seed,
            )
            cp_vals = [u["clean_preservation_gain"] for u in units if u["clean_preservation_gain"] is not None]
            cp_s = (
                summarize_unit_metric(cp_vals, n_resamples=n_resamples, seed=seed)
                if cp_vals
                else {"mean": None, "ci_low": None, "ci_high": None}
            )
            sg_vals = [u["system_gain_vs_frozen"] for u in units if u["system_gain_vs_frozen"] is not None]
            sg_s = (
                summarize_unit_metric(sg_vals, n_resamples=n_resamples, seed=seed)
                if sg_vals
                else {"mean": None, "ci_low": None, "ci_high": None}
            )

            row = {
                "task": task,
                "dataset": dataset,
                "paradigm": paradigm,
                "decoder": decoder,
                "endpoint": endpoint,
                "protocol": protocol,
                "interface": interface,
                "metric": metric,
                "model": model,
                "n_units": sys_s["n_units"],
                "clean_score": clean_s["mean"],
                "noisy_score": noisy_s["mean"],
                "system_score": sys_s["mean"],
                "system_score_ci_low": sys_s["ci_low"],
                "system_score_ci_high": sys_s["ci_high"],
                "corruption_loss": loss_s["mean"],
                "plugin_gain": pg_s["mean"],
                "plugin_gain_ci_low": pg_s["ci_low"],
                "plugin_gain_ci_high": pg_s["ci_high"],
                "plugin_gain_p_wilcoxon": pg_s["p_value"],
                "plugin_gain_q_holm": None,
                "negative_gain_unit_fraction": pg_s["negative_unit_fraction"],
                "system_gain_vs_frozen": sg_s["mean"],
                "clean_preservation_gain": cp_s["mean"],
                "clean_preservation_ci_low": cp_s["ci_low"],
                "clean_preservation_ci_high": cp_s["ci_high"],
            }
            stratum_rows.append(row)
            p_vals.append(None if model == "Identity" else pg_s["p_value"])

        q_vals = holm_bonferroni(p_vals)
        for row, qv in zip(stratum_rows, q_vals):
            row["plugin_gain_q_holm"] = qv

        # Ordinal rank by descending system_score within stratum
        ordered = sorted(stratum_rows, key=lambda r: float(r["system_score"]), reverse=True)
        for rank, row in enumerate(ordered, start=1):
            row["rank_system_score"] = rank
        summary_rows.extend(ordered)

    return summary_rows


def evaluate(
    denoisers: Union[BaseDenoiser, Sequence[BaseDenoiser]],
    adapters: Sequence[TaskAdapter],
    output_dir: Optional[Union[str, Path]] = None,
    protocols: Sequence[str] = ("frozen_clean", "noise_augmented"),
    artifacts: Sequence[str] = ("EOG", "EMG", "ECG", "motion"),
    snr_db: Sequence[float] = (-5.0, 0.0, 5.0),
    limit_splits: Optional[int] = None,
    device: str = "cuda:0",
    run_profiling: bool = True,
    bootstrap_resamples: int = 5000,
) -> Dict[str, object]:
    """Run MTB-EEG evaluation for one or more denoisers across one or more TaskAdapters."""
    den_list = [denoisers] if isinstance(denoisers, BaseDenoiser) else list(denoisers)
    all_cells: List[Dict[str, object]] = []
    all_signals: List[Dict[str, object]] = []

    for adapter in adapters:
        splits = adapter.list_splits(limit=limit_splits)
        for sp in splits:
            bundle = adapter.load_split(
                dataset=sp["dataset"],
                paradigm=sp["paradigm"],
                split_id=sp["split_id"],
                protocols=protocols,
                device=device,
            )
            cells, sigs = evaluate_split(
                bundle=bundle,
                denoisers=den_list,
                artifacts=artifacts,
                snr_db=snr_db,
            )
            all_cells.extend(cells)
            all_signals.extend(sigs)

    summary = aggregate_task_rows(all_cells, n_resamples=bootstrap_resamples)
    efficiency_rows: List[Dict[str, object]] = []
    if run_profiling:
        for den in den_list:
            try:
                efficiency_rows.append(profile_denoiser(den, shape=(8, 22, 1024), sfreq=256.0, warmup=1, repeats=3))
            except Exception as exc:
                efficiency_rows.append({"model": den.name, "error": str(exc)})

    result = {
        "summary": summary,
        "cells": all_cells,
        "signals": all_signals,
        "efficiency": efficiency_rows,
        "protocol_version": load_protocol().get("version", "mtb-eeg-v1.0"),
        "denoisers": [d.metadata() for d in den_list],
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        _write_csv(out / "standard_results.csv", summary)
        _write_csv(out / "standard_cells.csv", all_cells)
        _write_csv(out / "signal_results.csv", all_signals)
        _write_csv(out / "efficiency_results.csv", efficiency_rows)
        (out / "run_metadata.json").write_text(
            json.dumps(
                {
                    "protocol_version": result["protocol_version"],
                    "denoisers": result["denoisers"],
                    "n_summary_rows": len(summary),
                    "n_cell_rows": len(all_cells),
                    "n_signal_rows": len(all_signals),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return result
