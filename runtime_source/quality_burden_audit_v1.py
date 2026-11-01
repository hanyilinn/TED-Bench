#!/usr/bin/env python3
"""Balanced, test-blind waveform-quality audit for MI, emotion, and sleep.

This script deliberately reports artifact *proxies*, not artifact ground truth.
Every source is reduced to deterministic 2-second windows, each recording is
capped at the same number of windows, and dataset summaries first aggregate
within recording so long recordings cannot dominate the result.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


METRICS = (
    "abs_median_uv", "p2p_median_uv", "derivative_rms_ratio",
    "flatline_fraction", "tail_fraction", "excess_kurtosis",
    "ama_bad_channel_fraction", "lf_ratio_0p5_4", "hf_ratio_30_45",
    "spectral_entropy",
)


def stable_seed(base: int, text: str) -> int:
    h = hashlib.sha256(f"{base}/{text}".encode()).digest()
    return int.from_bytes(h[:8], "little") % (2**32)


def choose_indices(n: int, limit: int, seed: int) -> np.ndarray:
    if n <= limit:
        return np.arange(n, dtype=np.int64)
    return np.sort(np.random.default_rng(seed).choice(n, limit, replace=False))


def spectral_channel_indices(n_channels: int, limit: int) -> np.ndarray:
    if n_channels <= limit:
        return np.arange(n_channels)
    return np.unique(np.rint(np.linspace(0, n_channels - 1, limit)).astype(int))


def window_metrics(x: np.ndarray, fs: float, spectral_limit: int) -> dict[str, float]:
    """Compute scale-aware and scale-invariant metrics for [channels,time]."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != int(round(2.0 * fs)):
        raise ValueError((x.shape, fs))
    eps = np.finfo(np.float64).eps
    absx = np.abs(x)
    ch_rms = np.sqrt(np.mean(x * x, axis=1))
    dx = np.diff(x, axis=1)
    diff_ratio = np.sqrt(np.mean(dx * dx, axis=1)) / np.maximum(ch_rms, eps)
    ch_med_abs = np.median(absx, axis=1)
    tail = np.mean(absx > (5.0 * np.maximum(ch_med_abs[:, None], eps)), axis=1)
    flat = np.mean(np.abs(dx) <= (1e-6 * np.maximum(ch_rms[:, None], eps)), axis=1)
    centered = x - np.mean(x, axis=1, keepdims=True)
    m2 = np.mean(centered * centered, axis=1)
    kurt = np.mean(centered**4, axis=1) / np.maximum(m2 * m2, eps) - 3.0

    # Exact self-contained relative rule in AMA-EEG's custom channel detector.
    ama_threshold = 3.0 * np.median(absx)
    ama_bad = np.mean(np.mean(absx > ama_threshold, axis=1) > 0.4)

    ci = spectral_channel_indices(x.shape[0], spectral_limit)
    sx = x[ci] - np.mean(x[ci], axis=1, keepdims=True)
    taper = np.hanning(sx.shape[1])[None, :]
    power = np.abs(np.fft.rfft(sx * taper, axis=1)) ** 2
    freq = np.fft.rfftfreq(sx.shape[1], d=1.0 / fs)
    total_mask = (freq >= 0.5) & (freq <= min(45.0, fs / 2.0))
    total = np.sum(power[:, total_mask], axis=1)
    lf = np.sum(power[:, (freq >= 0.5) & (freq < 4.0)], axis=1) / np.maximum(total, eps)
    if fs / 2.0 >= 45.0:
        hf = np.sum(power[:, (freq >= 30.0) & (freq <= 45.0)], axis=1) / np.maximum(total, eps)
    else:
        hf = np.full(len(ci), np.nan)
    p = power[:, total_mask] / np.maximum(total[:, None], eps)
    entropy = -np.sum(p * np.log(np.maximum(p, eps)), axis=1) / math.log(max(p.shape[1], 2))

    return {
        "abs_median_uv": float(np.median(ch_med_abs)),
        "p2p_median_uv": float(np.median(np.ptp(x, axis=1))),
        "derivative_rms_ratio": float(np.median(diff_ratio)),
        "flatline_fraction": float(np.median(flat)),
        "tail_fraction": float(np.median(tail)),
        "excess_kurtosis": float(np.median(kurt)),
        "ama_bad_channel_fraction": float(ama_bad),
        "lf_ratio_0p5_4": float(np.median(lf)),
        "hf_ratio_30_45": float(np.nanmedian(hf)),
        "spectral_entropy": float(np.median(entropy)),
    }


def iter_mi(project: Path, protocol: dict):
    base = project / "prepared_cache_clean_cross_session_v1" / "openbmi_mi"
    cap, seed = protocol["sampling"]["max_windows_per_recording"], protocol["seed"]
    for subdir in sorted(base.glob("S*")):
        for sess in ("session1", "session2"):
            path = subdir / f"{sess}_clean.npy"
            if not path.is_file():
                continue
            a = np.load(path, mmap_mode="r")
            # Each 4-s trial yields two non-overlapping 2-s windows.
            n = len(a) * 2
            rid = f"{subdir.name}/{sess}"
            for j in choose_indices(n, cap, stable_seed(seed, "mi/" + rid)):
                trial, half = divmod(int(j), 2)
                x = np.asarray(a[trial, :, half * 512:(half + 1) * 512])
                yield "motor_imagery", "openbmi_mi", rid, subdir.name, sess, int(j), x, 256.0


def iter_emotion(project: Path, dataset: str, protocol: dict):
    base = project / "emotion_libeer" / "stage1_idea2_ft" / "corpus" / dataset
    cap, seed = protocol["sampling"]["max_windows_per_recording"], protocol["seed"]
    for npz_path in sorted(base.glob("p*.npz"), key=lambda p: int(p.stem[1:])):
        part = npz_path.stem
        meta = json.loads(npz_path.with_suffix(".json").read_text())
        subject, session = str(meta["subject"]), str(meta["session"])
        with np.load(npz_path) as z:
            for split in ("X_train", "X_val"):
                a = z[split]
                rid = f"{part}/{split[2:]}"
                idx = choose_indices(len(a), cap, stable_seed(seed, f"{dataset}/{rid}"))
                for j in idx:
                    yield "emotion", f"{dataset}_emotion", rid, subject, session, int(j), a[j], 256.0


def iter_sleep(project: Path, dataset: str, protocol: dict):
    sys.path.insert(0, str(project))
    from tasks.sleep.loader_npz import list_recordings, load_recording
    cap, seed = protocol["sampling"]["max_windows_per_recording"], protocol["seed"]
    points = 200
    for rec in list_recordings(dataset):
        a, labels, meta = load_recording(dataset, rec)
        idx = choose_indices(len(a), cap, stable_seed(seed, f"{dataset}/{rec}/epochs"))
        rng = np.random.default_rng(stable_seed(seed, f"{dataset}/{rec}/crops"))
        offsets = rng.integers(0, a.shape[1] - points + 1, size=len(idx))
        for j, off in zip(idx, offsets):
            x = a[int(j), int(off):int(off) + points]
            # Session field is a night identifier; label is retained for later
            # balance diagnostics but is not used in the quality metric.
            yield "sleep", f"{dataset}_sleep", rec, str(meta["person"]), str(meta["night"]), int(j), x, 100.0, int(labels[int(j)])


def quantile(values: list[float], q: float) -> float:
    a = np.asarray(values, dtype=float)
    return float(np.nanquantile(a, q)) if np.any(np.isfinite(a)) else float("nan")


def summarize(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for group, rs in sorted(groups.items()):
        rec = {k: v for k, v in zip(keys, group)}
        rec["n_windows"] = len(rs)
        for m in METRICS:
            vals = [float(r[m]) for r in rs]
            rec[m + "_median"] = quantile(vals, 0.5)
            rec[m + "_q90"] = quantile(vals, 0.9)
        out.append(rec)
    return out


def write_csv(path: Path, rows: list[dict], compress: bool = False) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    opener = gzip.open if compress else open
    kwargs = {"mode": "wt", "newline": "", "encoding": "utf-8"}
    with opener(path, **kwargs) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--datasets", nargs="+",
        choices=("openbmi_mi", "seed_emotion", "seediv_emotion",
                 "sleepedf78_sleep", "mass_ss3_sleep"),
        default=("openbmi_mi", "seed_emotion", "seediv_emotion",
                 "sleepedf78_sleep", "mass_ss3_sleep"),
        help="Optional shard selection; use separate output directories per shard.",
    )
    args = ap.parse_args()
    protocol_bytes = args.protocol.read_bytes()
    protocol = json.loads(protocol_bytes)
    out = args.out_dir
    planned = [out / p for p in protocol["planned_outputs"]]
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing non-empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    source_map = {
        "openbmi_mi": lambda: iter_mi(args.project, protocol),
        "seed_emotion": lambda: iter_emotion(args.project, "seed", protocol),
        "seediv_emotion": lambda: iter_emotion(args.project, "seediv", protocol),
        "sleepedf78_sleep": lambda: iter_sleep(args.project, "sleepedf78", protocol),
        "mass_ss3_sleep": lambda: iter_sleep(args.project, "mass_ss3", protocol),
    }
    sources = [source_map[name]() for name in args.datasets]
    rows: list[dict] = []
    spec_limit = int(protocol["sampling"]["multichannel_spectral_channels"])
    for source in sources:
        for item in source:
            # Sleep adds label as a ninth element.
            if len(item) == 9:
                task, dataset, recording, subject, session, wi, x, fs, label = item
            else:
                task, dataset, recording, subject, session, wi, x, fs = item
                label = ""
            metrics = window_metrics(x, fs, spec_limit)
            rows.append({
                "task": task, "dataset": dataset, "recording": recording,
                "subject": subject, "session": session, "window_index": wi,
                "label": label, "fs_hz": fs, **metrics,
            })
            if len(rows) % 5000 == 0:
                print(f"[quality-audit] windows={len(rows)} dataset={dataset}", flush=True)

    recording_rows = summarize(rows, ("task", "dataset", "recording", "subject", "session"))
    # Equal recording weight: summarize recording medians, not raw windows.
    pseudo = []
    for r in recording_rows:
        pseudo.append({
            "task": r["task"], "dataset": r["dataset"],
            **{m: r[m + "_median"] for m in METRICS},
        })
    dataset_rows = summarize(pseudo, ("task", "dataset"))
    write_csv(out / "window_metrics.csv.gz", rows, compress=True)
    write_csv(out / "recording_summary.csv", recording_rows)
    write_csv(out / "dataset_summary.csv", dataset_rows)
    manifest = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "requested_datasets": list(args.datasets),
        "n_windows": len(rows), "n_recordings": len(recording_rows),
        "datasets": {r["dataset"]: r["n_windows"] for r in dataset_rows},
        "outputs": [p.name for p in planned],
        "guardrails": protocol["interpretation_guardrails"],
    }
    (out / "audit_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
