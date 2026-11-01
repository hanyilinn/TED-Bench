#!/usr/bin/env python3
"""Independent local arithmetic/schedule audit of the FACED 2x2 summary."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


CONFIGS = ("z_segment", "z_trial", "rms_segment", "rms_trial")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--schedule", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    report = args.report.read_text(encoding="utf-8")
    assert summary["amendment_id"] == schedule["amendment_id"]
    assert summary["confirmation_access"] is False
    assert schedule["seed"] == 20260927
    assert len(summary["subjects"]) == 20
    assert summary["subjects"] == schedule["development_subjects"]
    jobs = schedule["jobs"]
    assert len(jobs) == 320
    assert len({(j["subject"], j["family"], j["config"]) for j in jobs}) == 320
    assert {j["subject"] for j in jobs} == set(summary["subjects"])
    for block in range(80):
        four = jobs[4 * block:4 * block + 4]
        assert {j["block"] for j in four} == {block}
        assert len({(j["subject"], j["family"]) for j in four}) == 1
        assert {j["config"] for j in four} == set(CONFIGS)
        assert {j["gpu"] for j in four} == {0, 1, 2, 3}
    for config in CONFIGS:
        means = {}
        for family in FAMILIES:
            cell = summary["families"][family]["cells"][config]
            scores = cell["scores"]
            assert len(scores) == (18 if family.startswith("V") else 16)
            mean = statistics.mean(row["macro_f1"] for row in scores.values())
            assert abs(mean - cell["macro_f1"]["mean"]) < 1e-12
            assert abs(mean - summary["configs"][config]["family_means"][family]) < 1e-12
            means[family] = mean
        passing = [family for family, mean in means.items() if mean >= 0.55]
        assert passing == summary["configs"][config]["passing_families"]
        assert len(passing) == summary["configs"][config]["n_passing_families"]
        row = "| " + config + " | " + " | ".join(f"{means[f]:.4f}" for f in FAMILIES)
        assert row in report
    selected = max(CONFIGS, key=lambda c: (
        summary["configs"][c]["n_passing_families"],
        summary["configs"][c]["unweighted_mean_of_family_means"],
        -CONFIGS.index(c)))
    assert selected == summary["selected_config"]
    assert summary["selected_config_advance"] == (
        summary["configs"][selected]["n_passing_families"] >= 3)
    print("PASS: 320 unique balanced jobs, subject-level means, report values, fixed selection/gate")
    print("selected:", selected, "pass families:",
          summary["configs"][selected]["n_passing_families"])
    for family in FAMILIES:
        contrasts = summary["families"][family]["paired_factor_contrasts"]
        print(family, "normalizer", round(contrasts["normalizer_rms_minus_z"]["mean"], 4),
              "trial_loss", round(contrasts["supervision_trial_minus_segment"]["mean"], 4),
              "interaction", round(contrasts["interaction"]["mean"], 4))


if __name__ == "__main__":
    main()
