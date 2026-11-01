#!/usr/bin/env python3
"""Independent local recomputation of every descriptive DEAP condition-table cell."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = read(args.source)
    table = read(args.table)
    prior = json.loads(args.source_audit.read_text(encoding="utf-8"))
    observed: dict[tuple[str, str, str, float], dict[int, dict]] = defaultdict(dict)
    for row in source:
        key = (row["family"], row["denoiser"], row["artifact"], float(row["snr_db"]))
        subject = int(row["subject"])
        if subject in observed[key]:
            raise RuntimeError(f"duplicate source observation {key}/{subject}")
        observed[key][subject] = row
    failures = []
    if len(source) != 2880 or len(table) != len(observed) != 144:
        failures.append("source/table coverage")
    for item in table:
        key = (item["family"], item["denoiser"], item["artifact"], float(item["snr_db"]))
        participants = observed[key]
        if len(participants) != 20 or len(item) != 16:
            failures.append(f"coverage/schema {key}")
            continue
        recovery = np.array([float(participants[s]["processed_macro_f1"])
                             - float(participants[s]["noisy_macro_f1"])
                             for s in sorted(participants)], dtype=float)
        degradation = np.array([float(participants[s]["clean_macro_f1"])
                                - float(participants[s]["noisy_macro_f1"])
                                for s in sorted(participants)], dtype=float)
        values = {
            "mean_clean_macro_f1": np.mean([float(r["clean_macro_f1"]) for r in participants.values()]),
            "mean_noisy_macro_f1": np.mean([float(r["noisy_macro_f1"]) for r in participants.values()]),
            "mean_processed_macro_f1": np.mean([float(r["processed_macro_f1"]) for r in participants.values()]),
            "mean_degradation": degradation.mean(),
            "mean_recovery": recovery.mean(),
            "median_subject_recovery": np.median(recovery),
        }
        for field, expected in values.items():
            if abs(float(item[field]) - expected) > 1e-12:
                failures.append(f"{field} {key}")
        if int(item["positive_subjects"]) != int(sum(recovery > 0)):
            failures.append(f"positive count {key}")
        seed = int(hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:8], 16)
        indices = np.random.default_rng(seed).integers(0, 20, (20000, 20))
        interval = np.percentile(np.mean(recovery[indices], axis=1), [2.5, 97.5])
        if (abs(float(item["descriptive_bootstrap_ci95_low"]) - interval[0]) > 1e-12
                or abs(float(item["descriptive_bootstrap_ci95_high"]) - interval[1]) > 1e-12):
            failures.append(f"bootstrap interval {key}")
        if (int(item["n_subjects"]) != 20
                or item["alpha_values"] != "|".join(str(v) for v in sorted(
                    {float(r["alpha"]) for r in participants.values()}))):
            failures.append(f"metadata {key}")
    actual_hash = hashlib.sha256(args.table.read_bytes()).hexdigest()
    if actual_hash != prior["output_sha256"]["table"]:
        failures.append("table hash differs from source audit")
    result = {"status": "PASS" if not failures else "FAIL",
              "scope": "independent local cell arithmetic, bootstrap reproduction and source/output hash; no raw EEG or checkpoints reread",
              "source_rows": len(source), "table_cells": len(table),
              "checked_cell_statistics": len(table) * 9,
              "failures": failures, "table_sha256": actual_hash}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "failures": failures,
                      "cells": len(table)}, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
