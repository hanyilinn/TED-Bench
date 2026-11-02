#!/usr/bin/env python3
"""Aggregate run_mi_v2_artifact_eval.py results into the denoiser benchmark report.

Reads every complete split under a set of result roots
  {RESULTS_ROOT}/{task}/{paradigm}/{split}/
and emits, under analysis_mi_v2_artifact_eval/:

  balanced_accuracy_long.csv    - per-split raw balanced accuracy, one row per pipeline cell
  aggregated.csv                - per-cell mean +/- std over splits
  clean_baseline_check.csv      - frozen_clean@clean vs the accepted decoder_v2 baseline table
  denoising_quality.csv         - per-denoiser signal metrics aggregated over splits
  ANALYSIS_MI_V2_ARTIFACT_EVAL.md - readable report (summary panels + per-noise appendix)

The benchmark denoiser set grew from 2 (EEGDnet, EEGIFNet) to 5 by adding
SimpleCNN / ResCNN / CT_DCENet. The extra denoisers were run with the identical
runner into a separate result root (results_mi_v2_artifact_eval_5den), so each
manifest stays self-consistent (identity_sha256 includes the denoiser list). This
script scans BOTH roots and merges per split, unioning the denoiser-specific cells.
Clean / raw-noisy cells (denoiser-independent) are taken from the first complete
manifest only after checking shared inputs, split metadata, and baseline metrics.

Cell schema (verified against run_mi_v2_artifact_eval.py eval section):
  clean[clf][frozen_clean|noise_augmented]                 = that classifier on raw clean test
  clean[clf][denoiser_aware][den]                          = DA model (trained with den) on raw clean test
  conditions["{noise}_{snr}dB"].noisy[clf][frozen_clean|noise_augmented]
                                                           = that classifier on raw noisy test
  conditions[..].denoisers[den].classifiers[clf][p]        = classifier trained under protocol p, on
                                                             denoiser(den, noisy test). For p==denoiser_aware
                                                             the classifier is the DA model of that denoiser.
The script only reads status=="complete" splits and is idempotent.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Primary 2-denoiser sweep; then the batch that added SimpleCNN/ResCNN/CT_DCENet.
RESULTS_ROOTS = [
    PROJECT_ROOT / "results_mi_v2_artifact_eval",
    PROJECT_ROOT / "results_mi_v2_artifact_eval_5den",
]
OUT = PROJECT_ROOT / "analysis_mi_v2_artifact_eval"

CLASSIFIERS = ("EEGNetRef", "IFNet")
# Canonical display order. Cells are only emitted when the underlying data exists
# (presence-driven), so partially-run batches produce empty-but-valid output.
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN", "ResCNN", "CT_DCENet")
NOISE_TYPES = ("EOG", "EMG", "ECG", "motion")
SNR_DBS = (-5.0, 0.0, 5.0)

# task, dataset label, paradigm label
TASK_LABEL = {"mi_bci": "BCIC-IV-2a", "openbmi_mi": "OpenBMI SM20"}
PARADIGM_LABEL = {"zero_cal": "Cross-subject / zero-calibration", "cross_session": "Cross-session"}
MODEL_LABEL = {"EEGNetRef": "EEGNet", "IFNet": "IFNet"}
# accepted-baseline table dataset/paradigm labels to artifact_eval task/paradigm keys
EXPECTED_SPLITS = {
    ("mi_bci", "zero_cal"): [f"fold_{i}" for i in range(9)],
    ("mi_bci", "cross_session"): [f"A{i:02d}" for i in range(1, 10)],
    ("openbmi_mi", "zero_cal"): [f"fold_{i}" for i in range(5)],
    ("openbmi_mi", "cross_session"): [f"S{i:02d}" for i in range(1, 55)],
}
CONDITION_KEYS = sorted(
    f"{noise}_{float(snr):.1f}dB" for noise in NOISE_TYPES for snr in SNR_DBS
)
_AVG_KEYS = {
    "all_noisy": CONDITION_KEYS,
    **{f"{float(snr):.1f}dB": [f"{n}_{float(snr):.1f}dB" for n in NOISE_TYPES] for snr in SNR_DBS},
}

# Train-protocol shorthand for column headers / labels
_SHORT_PROTO = {"frozen_clean": "frozen", "noise_augmented": "aug", "denoiser_aware": "DA"}


def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _ba(metrics: dict | None) -> float | None:
    if not metrics:
        return None
    return float(metrics["balanced_accuracy"])


def _mean_std(values: list[float]) -> tuple[float, float, int]:
    if not values:
        return float("nan"), float("nan"), 0
    arr = np.asarray(values, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), std, int(len(arr))


def _cell_value(split_data: dict, ck: str | None, classifier: str, proto: str, den: str | None) -> float | None:
    """Balanced accuracy for one pipeline cell of one split.

    ck==None means the clean test. den==None means raw input (no test-time denoiser).
    """
    if ck is None:
        if proto == "denoiser_aware":
            return _ba(split_data["clean"][classifier]["denoiser_aware"].get(den))
        if den is not None:
            # denoisers are only applied to noisy input; there is no denoised-clean eval
            return None
        return _ba(split_data["clean"][classifier].get(proto))
    if den is None:
        # The historical source schema omitted DA raw-noisy prediction. This is
        # missing evidence, not an invalid deployment ablation. New controls
        # are stored separately and normalized by benchmark_v1/adapters.py.
        if proto == "denoiser_aware":
            return None
        return _ba(split_data["noisy"][ck][classifier].get(proto))
    if proto == "denoiser_aware":
        # Select the historical DA checkpoint coupled to this denoiser.
        return _ba(split_data["denoised"][ck][den][classifier].get("denoiser_aware"))
    return _ba(split_data["denoised"][ck][den][classifier].get(proto))


def _pairing_signature(data: dict) -> str:
    """Fields that must be identical before unioning different denoiser batches."""
    if set(data['conditions']) != set(CONDITION_KEYS):
        raise ValueError('Incomplete or unexpected historical condition grid')
    shared = {
        'split_meta': data['split_meta'],
        'window': data['window'],
        'clean': {clf: {p: values[p] for p in ('frozen_clean', 'noise_augmented')}
                  for clf, values in data['clean'].items()},
        'conditions': {ck: {name: data['conditions'][ck][name] for name in
                            ('noisy_sha256', 'spatial_mixing_sha256', 'noisy')}
                       for ck in CONDITION_KEYS},
    }
    return json.dumps(shared, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _load_splits() -> tuple[dict, dict]:
    """Return (split_pool, sig_pool).

    split_pool[(task,paradigm,split)] -> parsed data with denoised cells unioned
    across result roots. sig_pool[(task,paradigm,split,ck,den)] -> signal_metrics.
    """
    pool: dict = {}
    sig_pool: dict = {}
    for root in RESULTS_ROOTS:
        for task, par in EXPECTED_SPLITS:
            for split in EXPECTED_SPLITS[(task, par)]:
                mp = root / task / par / split / "manifest.json"
                if not mp.exists():
                    continue
                data = _read_json(mp)
                if data.get("status") != "complete":
                    continue
                signature = _pairing_signature(data)
                parsed = pool.setdefault((task, par, split), {"clean": None, "noisy": None, "denoised": {}, "pairing_signature": signature})
                if parsed['pairing_signature'] != signature:
                    raise ValueError(f'Cannot merge non-paired result roots: {task}/{par}/{split}: {mp}')
                if parsed["clean"] is None:
                    parsed["clean"] = data["clean"]
                    parsed["noisy"] = {ck: data["conditions"][ck]["noisy"] for ck in CONDITION_KEYS}
                else:
                    # Same split already seen in an earlier root: each tree
                    # evaluates clean denoiser_aware only for its own denoiser
                    # set, so union those sub-entries (do NOT drop them).
                    for clf_name, clf_clean in data["clean"].items():
                        tar_clf = parsed["clean"].setdefault(clf_name, {})
                        for den, val in clf_clean.get("denoiser_aware", {}).items():
                            target = tar_clf.setdefault("denoiser_aware", {})
                            if den in target and target[den] != val:
                                raise ValueError(f'Conflicting duplicate clean DA result: {mp}: {clf_name}/{den}')
                            target[den] = val
                for ck in CONDITION_KEYS:
                    den_map = data["conditions"].get(ck, {}).get("denoisers", {})
                    for den in den_map:
                        previous = parsed['denoised'].get(ck, {}).get(den)
                        if previous is not None and previous != den_map[den]['classifiers']:
                            raise ValueError(f'Conflicting duplicate denoiser result: {mp}: {ck}/{den}')
                        parsed["denoised"].setdefault(ck, {})[den] = den_map[den]["classifiers"]
                        signal_key = (task, par, split, ck, den)
                        signal = den_map[den].get("signal_metrics")
                        if signal_key in sig_pool and sig_pool[signal_key] != signal:
                            raise ValueError(f'Conflicting duplicate signal metrics: {mp}: {ck}/{den}')
                        sig_pool[signal_key] = signal
    return pool, sig_pool


def _present_denoisers(pool: dict) -> tuple[str, ...]:
    """Ordered denoisers that actually have data in the pool (canonical order, then extras)."""
    have: set[str] = set()
    for data in pool.values():
        for dm in data["denoised"].values():
            have |= set(dm)
    return tuple(d for d in DENOISERS if d in have) + tuple(sorted(have - set(DENOISERS)))


def _cell_specs(denoisers: Iterable[str]) -> list[tuple[str, str | None]]:
    """Pipeline cells to report, one per (train protocol, test-time denoiser).

    Order matches the original 2-denoiser report: raw frozen / raw aug first,
    then per denoiser frozen+den / aug+den / DA(den).
    """
    specs: list[tuple[str, str | None]] = [("frozen_clean", None), ("noise_augmented", None)]
    for den in denoisers:
        specs.append(("frozen_clean", den))
        specs.append(("noise_augmented", den))
        specs.append(("denoiser_aware", den))
    return specs


def _cell_header(proto: str, den: str | None) -> str:
    if den is None:
        return f"{_SHORT_PROTO[proto]}·raw"
    if proto == "denoiser_aware":
        return f"DA({den})"
    return f"{_SHORT_PROTO[proto]}·+{den}"


def _cell_by_group(pool: dict, task: str, par: str, classifier: str, group: str,
                   proto: str, den: str | None) -> list[float]:
    """For each split, average bal acc over the conditions in `group`, then collect.

    group in {'all_noisy','-5.0dB','0.0dB','5.0dB','clean'}.
    """
    keys: list[str | None] = list(_AVG_KEYS.get(group, [group])) if group != "clean" else [None]
    per_split: list[float] = []
    for (t, p, split), data in pool.items():
        if (t, p) != (task, par):
            continue
        vals = [_cell_value(data, ck, classifier, proto, den) for ck in keys]
        vals = [v for v in vals if v is not None]
        if vals:
            per_split.append(float(np.mean(vals)))
    return per_split


def write_long_csv(pool: dict, path: Path) -> None:
    denoisers = _present_denoisers(pool)
    rows: list[dict] = []
    for (task, par, split), data in pool.items():
        base = {"task": task, "paradigm": par, "split": split}
        for classifier in CLASSIFIERS:
            for proto, den_label in _cell_specs(denoisers):
                clean_v = _cell_value(data, None, classifier, proto, den_label)
                rows.append({
                    **base, "classifier": classifier, "train_protocol": proto,
                    "test_denoiser": den_label or "none", "input": "clean",
                    "noise_type": "", "snr_db": "", "balanced_accuracy": clean_v if clean_v is not None else "",
                })
                for ck in CONDITION_KEYS:
                    v = _cell_value(data, ck, classifier, proto, den_label)
                    noise, snr = ck.rsplit("_", 1)
                    rows.append({
                        **base, "classifier": classifier, "train_protocol": proto,
                        "test_denoiser": den_label or "none", "input": "noisy",
                        "noise_type": noise, "snr_db": snr, "balanced_accuracy": v if v is not None else "",
                    })
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} long rows -> {path}")


def aggregated_rows(pool: dict) -> list[dict]:
    denoisers = _present_denoisers(pool)
    out: list[dict] = []
    for task, par in EXPECTED_SPLITS:
        for classifier in CLASSIFIERS:
            for proto, den in _cell_specs(denoisers):
                den_tag = "none" if den is None else den
                for group in ["clean", "all_noisy", "-5.0dB", "0.0dB", "5.0dB"]:
                    vals = _cell_by_group(pool, task, par, classifier, group, proto, den)
                    m, s, n = _mean_std(vals)
                    out.append({
                        "task": task, "paradigm": par, "classifier": classifier,
                        "train_protocol": proto, "test_denoiser": den_tag,
                        "condition": group, "n": n,
                        "ba_mean_pct": "" if n == 0 else round(m * 100, 2),
                        "ba_std_pct": "" if n == 0 else round(s * 100, 2),
                    })
    return out


def write_aggregated_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} aggregated rows -> {path}")


def write_clean_baseline_check(pool: dict, path: Path) -> None:
    """frozen_clean@clean vs the accepted decoder_v2 table (paper_baselines/mi_v2)."""
    table_path = PROJECT_ROOT / "paper_baselines" / "mi_v2" / "final_baseline_table.csv"
    accepted: list[dict[str, Any]] = []
    with open(table_path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            accepted.append(row)
    rows: list[dict] = []
    for task, par in EXPECTED_SPLITS:
        for classifier in CLASSIFIERS:
            vals = _cell_by_group(pool, task, par, classifier, "clean", "frozen_clean", None)
            m, s, n = _mean_std(vals)
            m_pct = float("nan") if np.isnan(m) else round(m * 100, 2)
            # find accepted row
            acc = next(
                (r for r in accepted if r["dataset"] == TASK_LABEL[task]
                 and r["paradigm"] == PARADIGM_LABEL[par]
                 and r["model"] == MODEL_LABEL[classifier]),
                None,
            )
            acc_mean = float(acc["balanced_accuracy_mean_pct"]) if acc else float("nan")
            rows.append({
                "task": task, "paradigm": par, "classifier": classifier,
                "artifact_eval_frozen_clean_clean_pct": m_pct,
                "accepted_decoder_v2_pct": acc_mean,
                "delta_pct": (round(m_pct - acc_mean, 2) if not (np.isnan(m_pct) or np.isnan(acc_mean)) else ""),
                "n": n,
            })
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote clean-baseline check -> {path}")


def write_denoising_quality(sig_pool: dict, path: Path) -> None:
    metrics = ("CC", "RRMSE", "SNR_improvement")
    present: set[str] = set()
    for (t, p, split, ckk, den) in sig_pool:
        present.add(den)
    denoisers = tuple(d for d in DENOISERS if d in present) + tuple(sorted(present - set(DENOISERS)))
    rows: list[dict] = []
    for task, par in EXPECTED_SPLITS:
        for ck in CONDITION_KEYS:
            noise, snr = ck.rsplit("_", 1)
            for den in denoisers:
                vals = {m: [] for m in metrics}
                for (t, p, split, ckk, denk), sig in sig_pool.items():
                    if (t, p, ckk, denk) == (task, par, ck, den) and sig:
                        for m in metrics:
                            if m in sig:
                                vals[m].append(float(sig[m]))
                row: dict = {"task": task, "paradigm": par, "noise_type": noise,
                             "snr_db": snr, "denoiser": den}
                for m in metrics:
                    mm, ss, nn = _mean_std(vals[m])
                    row[f"{m}_mean"] = "" if nn == 0 else round(mm, 4)
                    row[f"{m}_std"] = "" if nn == 0 else round(ss, 4)
                    row[f"{m}_n"] = nn
                rows.append(row)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote denoising quality -> {path}")


def _fmt(m: float, s: float, n: int) -> str:
    if n == 0 or np.isnan(m):
        return "—"
    return f"{m * 100:.1f}±{s * 100:.1f}"


def report_markdown(pool: dict) -> str:
    denoisers = _present_denoisers(pool)
    lines: list[str] = []
    title = " & ".join(denoisers) if denoisers else "(no denoisers yet)"
    lines.append(f"# Denoiser benchmark — {title} — Motor-Imagery Artifact Benchmark")
    lines.append("")
    lines.append("Balanced accuracy in percent, mean ± sample std over folds/subjects (n per cell). "
                 "Benchmark reference (accepted decoder_v2 baseline): see `clean_baseline_check.csv`.")
    lines.append("")
    lines.append("## Notation")
    lines.append("")
    lines.append("- **frozen / augmented**: train protocol `frozen_clean` / `noise_augmented`.")
    lines.append("- **raw**: the classifier is evaluated directly on the (noisy or clean) test input.")
    lines.append("- **+denoiser**: the named denoiser is applied at test time, then the classifier runs "
                 "(frozen/augmented classifiers were trained without a denoiser in the loop).")
    lines.append("- **DA(denoiser)**: denoiser-aware classifiers, trained with the named denoiser in the loop "
                 "and evaluated on its denoised output.")
    lines.append("- **clean**: test set without injected noise. A denoiser is only applied to noisy input, so the clean row "
                 "only carries the raw / DA values that were actually evaluated.")
    lines.append("")
    for task, par in EXPECTED_SPLITS:
        n_exp = len(EXPECTED_SPLITS[(task, par)])
        n_done = sum(1 for (t, p, _s) in pool if (t, p) == (task, par))
        lines.append(f"## {TASK_LABEL[task]} — {PARADIGM_LABEL[par]}  (n={n_done}/{n_exp} splits)")
        lines.append("")
        for classifier in CLASSIFIERS:
            clean_frozen = _cell_by_group(pool, task, par, classifier, "clean", "frozen_clean", None)
            m, s, n = _mean_std(clean_frozen)
            lines.append(f"### {MODEL_LABEL[classifier]}  —  frozen_clean@clean = {_fmt(m, s, n)}  (reproduced clean baseline)")
            lines.append("")
            _append_panel_table(lines, pool, task, par, classifier, denoisers)
            _append_findings(lines, pool, task, par, classifier, denoisers)
    if len(pool) >= 44:
        lines.append("## Per-noise appendix")
        lines.append("")
        lines.append("Detailed tables: balanced accuracy per noise type × SNR for each pipeline cell. "
                     "Empty cells were not evaluated (denoisers are only applied to noisy input; the DA clean cell is the "
                     "DA model applied to raw clean).")
        lines.append("")
        for task, par in EXPECTED_SPLITS:
            n_done = sum(1 for (t, p, _s) in pool if (t, p) == (task, par))
            lines.append(f"### {TASK_LABEL[task]} — {PARADIGM_LABEL[par]}  (n={n_done}/{len(EXPECTED_SPLITS[(task, par)])})")
            lines.append("")
            for classifier in CLASSIFIERS:
                lines.append(f"#### {MODEL_LABEL[classifier]}")
                lines.append("")
                _append_noise_detail_table(lines, pool, task, par, classifier, denoisers)
    return "\n".join(lines)


def _append_panel_table(lines: list[str], pool: dict, task: str, par: str, classifier: str,
                        denoisers: tuple[str, ...]) -> None:
    cols = _cell_specs(denoisers)
    col_head = [_cell_header(proto, den) for proto, den in cols]
    groups = ["clean", "-5.0dB", "0.0dB", "5.0dB", "all_noisy"]
    rows_out: list[list[str]] = []
    for group in groups:
        row = [group]
        for proto, den in cols:
            vals = _cell_by_group(pool, task, par, classifier, group, proto, den)
            m, s, n = _mean_std(vals)
            if group == "clean" and proto in ("frozen_clean", "noise_augmented") and den is not None:
                row.append("—")
            else:
                row.append(_fmt(m, s, n))
        rows_out.append(row)
    lines.append("| condition | " + " | ".join(col_head) + " |")
    lines.append("|---:|" + "---:|" * len(col_head))
    for row in rows_out:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")


def _paired_diffs(pool: dict, task: str, par: str, classifier: str, group: str,
                  proto_a: str, den_a: str | None, proto_b: str, den_b: str | None) -> list[float]:
    """Per-split (value_a - value_b), averaged over the conditions in `group`."""
    keys: list[str | None] = list(_AVG_KEYS.get(group, [group])) if group != "clean" else [None]
    out: list[float] = []
    for (t, p, split), data in pool.items():
        if (t, p) != (task, par):
            continue
        a, b = [], []
        for ck in keys:
            va = _cell_value(data, ck, classifier, proto_a, den_a)
            vb = _cell_value(data, ck, classifier, proto_b, den_b)
            if va is not None and vb is not None:
                a.append(va)
                b.append(vb)
        if a:
            out.append(float(np.mean(np.asarray(a) - np.asarray(b))))
    return out


def _append_findings(lines: list[str], pool: dict, task: str, par: str, classifier: str,
                     denoisers: tuple[str, ...]) -> None:
    m, s, n = _mean_std(_cell_by_group(pool, task, par, classifier, "clean", "frozen_clean", None))
    lines.append(f"**Clean reference:** frozen_clean@clean = {m * 100:.1f}±{s * 100:.1f} (n={n}).")
    lines.append("")
    lines.append("Gain (balanced accuracy, pp) of each remedy relative to the **raw noisy** input:")
    lines.append("")
    rows: list[tuple[str, tuple[str, str | None], tuple[str, str | None]]] = []
    for den in denoisers:
        rows.append((f"frozen +{den}", ("frozen_clean", den), ("frozen_clean", None)))
        rows.append((f"augmented +{den}", ("noise_augmented", den), ("noise_augmented", None)))
        rows.append((f"DA({den})", ("denoiser_aware", den), ("frozen_clean", None)))
    groups = ["-5.0dB", "0.0dB", "5.0dB", "all_noisy"]
    lines.append("| remedy gain (pp vs raw noisy) | -5 dB | 0 dB | +5 dB | all noisy |")
    lines.append("|---|---:|---:|---:|---:|")
    for label, cell_a, cell_b in rows:
        gain_row = [label]
        for group in groups:
            diffs = _paired_diffs(pool, task, par, classifier, group, *cell_a, *cell_b)
            gm, _, gn = _mean_std(diffs)
            gain_row.append("—" if gn == 0 else f"{gm * 100:+.1f}")
        lines.append("| " + " | ".join(gain_row) + " |")
    # DA recovery ranking across denoisers (all noisy vs raw frozen) — the sweep summary.
    lines.append("")
    lines.append("Denoiser-aware (DA) recovery over all noisy conditions, best first:")
    rec: list[tuple[float, str]] = []
    for den in denoisers:
        diffs = _paired_diffs(pool, task, par, classifier, "all_noisy",
                              "denoiser_aware", den, "frozen_clean", None)
        dm, _, dn = _mean_std(diffs)
        if dn:
            rec.append((dm, den))
    rec.sort(reverse=True)
    if rec:
        lines.append("> " + "  /  ".join(f"**{den}** +{d * 100:.1f} pp" for d, den in rec) + ".")
    # EEGDnet-vs-EEGIFNet head-to-head retained when both are present (paper's focus pair).
    if "EEGDnet" in denoisers and "EEGIFNet" in denoisers:
        prefs: list[str] = []
        for label, pa, pb in [
            ("frozen_clean", ("frozen_clean", "EEGDnet"), ("frozen_clean", "EEGIFNet")),
            ("noise_augmented", ("noise_augmented", "EEGDnet"), ("noise_augmented", "EEGIFNet")),
            ("denoiser_aware", ("denoiser_aware", "EEGDnet"), ("denoiser_aware", "EEGIFNet")),
        ]:
            diffs = _paired_diffs(pool, task, par, classifier, "all_noisy", *pa, *pb)
            dm, _, dn = _mean_std(diffs)
            if dn == 0:
                continue
            winner = "EEGIFNet" if dm < 0 else "EEGDnet"
            prefs.append(f"{label}: {winner} by {abs(dm) * 100:.1f} pp")
        if prefs:
            lines.append("")
            lines.append("EEGDnet vs EEGIFNet over all noisy conditions: " + "; ".join(prefs) + ".")
    lines.append("")


def _append_noise_detail_table(lines: list[str], pool: dict, task: str, par: str, classifier: str,
                               denoisers: tuple[str, ...]) -> None:
    cols = _cell_specs(denoisers)
    col_head = [_cell_header(proto, den) for proto, den in cols]
    lines.append("| condition | " + " | ".join(col_head) + " |")
    lines.append("|---:|" + "---:|" * len(col_head))
    for ck in CONDITION_KEYS:
        row = [ck]
        for proto, den in cols:
            vals = []
            for (t, p, split), data in pool.items():
                if (t, p) == (task, par):
                    v = _cell_value(data, ck, classifier, proto, den)
                    if v is not None:
                        vals.append(v)
            m, s, n = _mean_std(vals)
            row.append(_fmt(m, s, n))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--results-root", action="append", type=Path, default=[],
                        help="extra result roots to scan (repeatable); defaults to the two canonical roots")
    args = parser.parse_args()
    if args.results_root:
        RESULTS_ROOTS.clear()
        RESULTS_ROOTS.extend(Path(r) if Path(r).is_absolute() else PROJECT_ROOT / r for r in args.results_root)
    out_dir = args.out_dir if args.out_dir.is_absolute() else PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pool, sig_pool = _load_splits()
    print(f"loaded {len(pool)} complete splits from roots: {[str(r) for r in RESULTS_ROOTS]}")
    missing = [
        (t, p, s) for (t, p), splits in EXPECTED_SPLITS.items() for s in splits
        if (t, p, s) not in pool
    ]
    if missing:
        print(f"WARNING: {len(missing)} expected splits not complete yet: "
              + ", ".join(f"{t}/{p}/{s}" for t, p, s in missing[:8]) + (" …" if len(missing) > 8 else ""))

    write_long_csv(pool, out_dir / "balanced_accuracy_long.csv")
    rows = aggregated_rows(pool)
    write_aggregated_csv(rows, out_dir / "aggregated.csv")
    write_clean_baseline_check(pool, out_dir / "clean_baseline_check.csv")
    write_denoising_quality(sig_pool, out_dir / "denoising_quality.csv")

    report = report_markdown(pool)
    (out_dir / "ANALYSIS_MI_V2_ARTIFACT_EVAL.md").write_text(report, encoding="utf-8")
    print(f"report -> {out_dir / 'ANALYSIS_MI_V2_ARTIFACT_EVAL.md'}")


if __name__ == "__main__":
    main()
