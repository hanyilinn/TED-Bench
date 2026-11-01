#!/usr/bin/env python3
"""Merge completed quality-audit shards and compute recording-level contrasts."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

from quality_burden_audit_v1 import METRICS


SCALE_INVARIANT = (
    "derivative_rms_ratio", "flatline_fraction", "tail_fraction",
    "excess_kurtosis", "ama_bad_channel_fraction", "lf_ratio_0p5_4",
    "hf_ratio_30_45", "spectral_entropy",
)
TECHNICAL_CORE = {
    "derivative_rms_ratio", "flatline_fraction", "tail_fraction",
    "excess_kurtosis", "ama_bad_channel_fraction",
}


def read_csv(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, mode="rt", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    # Positive means x tends to be larger than the MI reference y.
    return float(np.mean(x[:, None] > y[None, :]) - np.mean(x[:, None] < y[None, :]))


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    out = np.empty(len(pvalues), dtype=float)
    running = 0.0
    n = len(pvalues)
    for rank, i in enumerate(order):
        running = max(running, (n - rank) * pvalues[i])
        out[i] = min(1.0, running)
    return out.tolist()


def canonical_recording(dataset: str, recording: str) -> str:
    # Emotion shards audit train and validation subsets separately, but both
    # belong to one subject-session recording (pN).  Collapse them before any
    # inference to avoid treating the split as an independent replicate.
    return recording.split("/", 1)[0] if dataset.endswith("_emotion") else recording


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise SystemExit(f"refusing non-empty output directory: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    protocol_bytes = a.protocol.read_bytes()
    protocol = json.loads(protocol_bytes)
    expected = protocol["datasets"]
    recording_rows: list[dict] = []
    window_rows: list[dict] = []
    shard_manifests = {}
    for dataset in expected:
        shard = a.root / dataset
        manifest = json.loads((shard / "audit_manifest.json").read_text())
        if manifest["protocol_sha256"] != hashlib.sha256(protocol_bytes).hexdigest():
            raise RuntimeError(f"protocol mismatch: {dataset}")
        shard_manifests[dataset] = manifest
        recording_rows.extend(read_csv(shard / "recording_summary.csv"))
        window_rows.extend(read_csv(shard / "window_metrics.csv.gz"))
    # Rebuild recording summaries from windows at the actual acquisition unit.
    canonical_groups: dict[tuple, list[dict]] = {}
    for r in window_rows:
        key = (r["task"], r["dataset"], canonical_recording(r["dataset"], r["recording"]),
               r["subject"], r["session"])
        canonical_groups.setdefault(key, []).append(r)
    recording_rows = []
    for key, rs in sorted(canonical_groups.items()):
        row = dict(zip(("task", "dataset", "recording", "subject", "session"), key))
        row["n_windows"] = len(rs)
        for m in METRICS:
            vals = np.asarray([float(r[m]) for r in rs])
            row[m + "_median"] = float(np.nanmedian(vals))
            row[m + "_q90"] = float(np.nanquantile(vals, 0.9))
        recording_rows.append(row)
    write_csv(a.out_dir / "recording_summary_all.csv", recording_rows)

    by_dataset: dict[str, list[dict]] = {}
    for r in recording_rows:
        by_dataset.setdefault(r["dataset"], []).append(r)
    reference = by_dataset["openbmi_mi"]
    contrasts = []
    for dataset in expected:
        if dataset == "openbmi_mi":
            continue
        p_start = len(contrasts)
        for metric in SCALE_INVARIANT:
            field = metric + "_median"
            x = np.asarray([float(r[field]) for r in by_dataset[dataset]])
            y = np.asarray([float(r[field]) for r in reference])
            x, y = x[np.isfinite(x)], y[np.isfinite(y)]
            p = float(mannwhitneyu(x, y, alternative="greater").pvalue)
            contrasts.append({
                "dataset": dataset, "reference": "openbmi_mi", "metric": metric,
                "metric_family": "technical_core" if metric in TECHNICAL_CORE else "physiology_sensitive",
                "n_recordings": len(x), "n_reference": len(y),
                "target_median": float(np.median(x)),
                "reference_median": float(np.median(y)),
                "median_difference": float(np.median(x) - np.median(y)),
                "cliffs_delta": cliffs_delta(x, y),
                "p_one_sided_target_greater": p,
            })
        adjusted = holm([r["p_one_sided_target_greater"] for r in contrasts[p_start:]])
        for r, value in zip(contrasts[p_start:], adjusted):
            r["p_holm_within_dataset"] = value
    write_csv(a.out_dir / "recording_level_contrasts_vs_mi.csv", contrasts)

    # Rare artifact bursts disappear from medians.  Derive fixed thresholds
    # from MI windows, then report the within-recording exceedance rate so long
    # recordings and datasets with more recordings still cannot dominate.
    threshold_metrics = (
        "derivative_rms_ratio", "flatline_fraction", "tail_fraction",
        "excess_kurtosis", "ama_bad_channel_fraction", "lf_ratio_0p5_4",
        "hf_ratio_30_45",
    )
    mi_windows = [r for r in window_rows if r["dataset"] == "openbmi_mi"]
    thresholds = {
        m: float(np.nanquantile([float(r[m]) for r in mi_windows], 0.95))
        for m in threshold_metrics
    }
    wr_groups: dict[tuple[str, str], list[dict]] = {}
    for r in window_rows:
        unit = canonical_recording(r["dataset"], r["recording"])
        wr_groups.setdefault((r["dataset"], unit), []).append(r)
    exceedance_rows = []
    for (dataset, recording), rs in sorted(wr_groups.items()):
        row = {"dataset": dataset, "recording": recording, "n_windows": len(rs)}
        for m in threshold_metrics:
            vals = np.asarray([float(r[m]) for r in rs])
            row[m + "_mi_q95"] = thresholds[m]
            row[m + "_exceedance_rate"] = float(np.mean(vals > thresholds[m]))
        exceedance_rows.append(row)
    write_csv(a.out_dir / "mi_q95_exceedance_by_recording.csv", exceedance_rows)
    exceedance_dataset_rows = []
    for dataset in expected:
        rs = [r for r in exceedance_rows if r["dataset"] == dataset]
        row = {"dataset": dataset, "n_recordings": len(rs)}
        for m in threshold_metrics:
            vals = [float(r[m + "_exceedance_rate"]) for r in rs]
            row[m + "_rate_median"] = float(np.median(vals))
            row[m + "_rate_q90"] = float(np.quantile(vals, 0.9))
        exceedance_dataset_rows.append(row)
    write_csv(a.out_dir / "mi_q95_exceedance_by_dataset.csv", exceedance_dataset_rows)

    manifest = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "n_recordings": len(recording_rows),
        "recordings_per_dataset": {k: len(v) for k, v in by_dataset.items()},
        "contrast_unit": "recording median; each recording has equal weight",
        "reference": "openbmi_mi",
        "mi_window_q95_thresholds": thresholds,
        "caveat": "Physiology-sensitive spectral metrics cannot by themselves identify artifact; preprocessing differs across corpus families; and the AMA relative rule changes meaning for single-channel versus multichannel recordings.",
        "shard_manifest_sha256": {
            k: hashlib.sha256((a.root / k / "audit_manifest.json").read_bytes()).hexdigest()
            for k in shard_manifests
        },
    }
    (a.out_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
