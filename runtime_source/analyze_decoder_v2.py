#!/usr/bin/env python3
"""Canonical motor-imagery v2 baseline summary.

Uniform decoder_v2 protocol: every cell is read from the run_decoder_v2.py
result trees (results_decoder_v2_bcic / results_decoder_v2_sm20). The earlier
paper-fidelity supplements (run_ifnet_paper_cs.py, run_eegnet_paper_cs.py
--fast) are demoted to diagnostics and are NOT part of the canonical table.

Historical v1/v2 diagnostics are archived under
_archive/20260902_mi_v2_cleanup/ and should not be mixed into the final table.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent


def _mean_std(values: Iterable[float]) -> tuple[float, float, int]:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), 0
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return float(arr.mean()), std, int(arr.size)


def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _zero_cal(root: Path, task: str, classifier: str) -> list[float]:
    values: list[tuple[int, float]] = []
    for path in sorted((PROJECT_ROOT / root / task).glob(f"fold_*/{classifier}/manifest.json")):
        data = _read_json(path)
        if data.get("status") == "complete":
            fold = int(data["dependency"]["fold"])
            values.append((fold, float(data["metrics"]["balanced_accuracy"])))
    return [value for _, value in sorted(values)]


def _decoder_cross_session(root: Path, task: str, classifier: str) -> list[float]:
    per_subject: dict[str, list[float]] = defaultdict(list)
    pattern = f"{task}/*/{classifier}/seed_*/manifest.json"
    for path in sorted((PROJECT_ROOT / root).glob(pattern)):
        data = _read_json(path)
        if data.get("status") != "complete":
            continue
        dep = data["dependency"]
        per_subject[str(dep["subject"])].append(float(data["metrics"]["balanced_accuracy"]))
    return [float(np.mean(per_subject[s])) for s in sorted(per_subject)]


def _pct_row(dataset: str, paradigm: str, model: str, values: list[float], source: str) -> dict:
    mean, std, n = _mean_std(values)
    return {
        "dataset": dataset,
        "paradigm": paradigm,
        "model": model,
        "n": n,
        "balanced_accuracy_mean_pct": round(mean * 100.0, 2),
        "balanced_accuracy_std_pct": round(std * 100.0, 2),
        "source": source,
    }


def build_rows() -> list[dict]:
    return [
        _pct_row("BCIC-IV-2a", "Cross-subject / zero-calibration", "IFNet",
                 _zero_cal(Path("results_decoder_v2_bcic"), "mi_bci", "IFNet"),
                 "results_decoder_v2_bcic"),
        _pct_row("BCIC-IV-2a", "Cross-subject / zero-calibration", "EEGNet",
                 _zero_cal(Path("results_decoder_v2_bcic"), "mi_bci", "EEGNetRef"),
                 "results_decoder_v2_bcic"),
        _pct_row("BCIC-IV-2a", "Cross-session", "IFNet",
                 _decoder_cross_session(Path("results_decoder_v2_bcic"), "mi_bci", "IFNet"),
                 "results_decoder_v2_bcic"),
        _pct_row("BCIC-IV-2a", "Cross-session", "EEGNet",
                 _decoder_cross_session(Path("results_decoder_v2_bcic"), "mi_bci", "EEGNetRef"),
                 "results_decoder_v2_bcic"),
        _pct_row("OpenBMI SM20", "Cross-subject / zero-calibration", "IFNet",
                 _zero_cal(Path("results_decoder_v2_sm20"), "openbmi_mi", "IFNet"),
                 "results_decoder_v2_sm20"),
        _pct_row("OpenBMI SM20", "Cross-subject / zero-calibration", "EEGNet",
                 _zero_cal(Path("results_decoder_v2_sm20"), "openbmi_mi", "EEGNetRef"),
                 "results_decoder_v2_sm20"),
        _pct_row("OpenBMI SM20", "Cross-session", "IFNet",
                 _decoder_cross_session(Path("results_decoder_v2_sm20"), "openbmi_mi", "IFNet"),
                 "results_decoder_v2_sm20"),
        _pct_row("OpenBMI SM20", "Cross-session", "EEGNet",
                 _decoder_cross_session(Path("results_decoder_v2_sm20"), "openbmi_mi", "EEGNetRef"),
                 "results_decoder_v2_sm20"),
    ]


def write_outputs(rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "final_baseline_table.csv"
    fieldnames = ["dataset", "paradigm", "model", "n",
                  "balanced_accuracy_mean_pct", "balanced_accuracy_std_pct", "source"]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    md_path = PROJECT_ROOT / "analysis_decoder_v2" / "FINAL_MI_V2_BASELINE_TABLE.md"
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("# Final Motor Imagery v2 Baseline Table\n\n")
        handle.write("Balanced accuracy is reported as mean +/- sample standard deviation in percent.\n\n")
        handle.write("| Dataset | Paradigm | Model | n | Balanced accuracy | Source |\n")
        handle.write("|---|---|---:|---:|---:|---|\n")
        for row in rows:
            handle.write(
                "| {dataset} | {paradigm} | {model} | {n} | "
                "{mean:.2f} +/- {std:.2f} | {source} |\n".format(
                    dataset=row["dataset"],
                    paradigm=row["paradigm"],
                    model=row["model"],
                    n=row["n"],
                    mean=row["balanced_accuracy_mean_pct"],
                    std=row["balanced_accuracy_std_pct"],
                    source=row["source"],
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("paper_baselines/mi_v2"))
    args = parser.parse_args()
    rows = build_rows()
    write_outputs(rows, PROJECT_ROOT / args.out_dir)
    print("Final MI v2 baseline table (balanced accuracy %, mean +/- std)")
    for row in rows:
        print(
            "{dataset:13s} | {paradigm:34s} | {model:6s} | n={n:3d} | "
            "{mean:5.2f} +/- {std:5.2f} | {source}".format(
                dataset=row["dataset"],
                paradigm=row["paradigm"],
                model=row["model"],
                n=row["n"],
                mean=row["balanced_accuracy_mean_pct"],
                std=row["balanced_accuracy_std_pct"],
                source=row["source"],
            )
        )


if __name__ == "__main__":
    main()
