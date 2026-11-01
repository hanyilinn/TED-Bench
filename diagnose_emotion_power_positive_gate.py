#!/usr/bin/env python3
"""Exact binomial diagnostic for the external-recovery consistency gate."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binom


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding="utf-8"))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    ids = [str(s) for s in source["subjects"]]
    effects = np.array([[source["families"][f]["subject_rows"][sid]["recovery"]
                         for f in FAMILIES] for sid in ids], dtype=float)
    residuals = effects - effects.mean(axis=0)
    result = []
    for scale in plan["residual_sd_multipliers"]:
        for target in plan["target_true_recovery_macro_f1"]:
            row = {"target": target, "sd_scale": scale, "families": {}}
            for j, family in enumerate(FAMILIES):
                p = float(np.mean(target + scale * residuals[:, j] > 1e-12))
                row["families"][family] = {
                    "empirical_positive_probability": p,
                    "exact_binomial_probability_of_75pct_consistency": {
                        str(n): float(binom.sf(math.ceil(0.75 * n) - 1, n, p))
                        for n in plan["n_eligible"]
                    },
                }
            result.append(row)
    print(json.dumps({"status": "descriptive_exact_binomial_diagnostic",
                      "independent_unit": "participant",
                      "assumption": "residual vector resampling with replacement from 20 frozen DEAP subjects",
                      "rows": result}, indent=2))


if __name__ == "__main__":
    main()
