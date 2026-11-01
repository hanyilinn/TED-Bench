#!/usr/bin/env python3
"""Exploratory subject-level DEAP arousal label-balance diagnostic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def spearman_description(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--confirmation-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.source_audit.read_text(encoding="utf-8"))
    result = json.loads(args.confirmation_summary.read_text(encoding="utf-8"))
    counts = {
        int(row["subject"]): row["class_counts_trials"]
        for row in audit["labels"]["A"]["subjects"]
    }
    rows = []
    for subject in result["subjects"]:
        balance = counts[int(subject)]
        dc = result["families"]["A_DC"]["subject_rows"][str(subject)]
        ts = result["families"]["A_TS"]["subject_rows"][str(subject)]
        rows.append({
            "subject": int(subject),
            "class_0_trials": int(balance["0"]),
            "class_1_trials": int(balance["1"]),
            "minority_trials": min(int(balance["0"]), int(balance["1"])),
            "deepconv_clean_macro_f1": float(dc["clean"]),
            "tsception_clean_macro_f1": float(ts["clean"]),
            "deepconv_minus_tsception_clean": float(dc["clean"] - ts["clean"]),
        })
    minority = np.asarray([row["minority_trials"] for row in rows])
    dc = np.asarray([row["deepconv_clean_macro_f1"] for row in rows])
    ts = np.asarray([row["tsception_clean_macro_f1"] for row in rows])
    delta = dc - ts
    groups = {}
    for label, mask in (("minority_under_10", minority < 10),
                        ("minority_at_least_10", minority >= 10)):
        groups[label] = {
            "n_subjects": int(mask.sum()),
            "deepconv_clean_mean": float(dc[mask].mean()) if mask.any() else None,
            "tsception_clean_mean": float(ts[mask].mean()) if mask.any() else None,
        }
    payload = {
        "status": "exploratory_post_confirmation_diagnostic",
        "independent_unit": "subject",
        "n_subjects": len(rows),
        "minority_trial_range": [int(minority.min()), int(minority.max())],
        "spearman_minority_vs_deepconv_clean": spearman_description(minority, dc),
        "spearman_minority_vs_tsception_clean": spearman_description(minority, ts),
        "spearman_minority_vs_decoder_gap": spearman_description(minority, delta),
        "groups": groups,
        "subjects": rows,
        "interpretation_limit": "Descriptive associations on the already-opened 20 subjects cannot identify a causal mechanism or validate a tuned decoder.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "label_balance.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        "# DEAP arousal label-balance diagnostic", "",
        "Exploratory, subject-level, n=20. No hypothesis-test p-values are used for method selection.",
        "", "| Association with minority-class trial count | Spearman rho |",
        "|---|---:|",
        f"| DeepConvNet clean macro-F1 | {payload['spearman_minority_vs_deepconv_clean']:+.3f} |",
        f"| TSception clean macro-F1 | {payload['spearman_minority_vs_tsception_clean']:+.3f} |",
        f"| DeepConvNet minus TSception | {payload['spearman_minority_vs_decoder_gap']:+.3f} |",
        "", f"Minority-class trial count ranges from {minority.min()} to {minority.max()} of 40 trials.",
        payload["interpretation_limit"],
    ]
    (args.out / "LABEL_BALANCE.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
