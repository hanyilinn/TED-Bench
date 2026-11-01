#!/usr/bin/env python3
"""Independent local arithmetic/schedule audit of the FACED window study."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


LENGTHS = (4, 8, 16)
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def main() -> None:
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
    assert len(jobs) == 160
    assert len({(j["subject"], j["family"], j["seconds"]) for j in jobs}) == 160
    assert {j["subject"] for j in jobs} == set(summary["subjects"])
    for block in range(80):
        pair = jobs[2 * block:2 * block + 2]
        assert {j["block"] for j in pair} == {block}
        assert len({(j["subject"], j["family"]) for j in pair}) == 1
        assert {j["seconds"] for j in pair} == {8, 16}
        assert {j["gpu"] for j in pair} == ({0, 1} if block % 2 == 0 else {2, 3})
    for seconds in LENGTHS:
        means = {}
        for family in FAMILIES:
            cell = summary["families"][family]["lengths"][f"{seconds}s"]
            scores = cell["scores"]
            assert len(scores) == (18 if family.startswith("V") else 16)
            mean = statistics.mean(r["macro_f1"] for r in scores.values())
            assert abs(mean - cell["macro_f1"]["mean"]) < 1e-12
            assert abs(mean - summary["lengths"][f"{seconds}s"]["family_means"][family]) < 1e-12
            means[family] = mean
        passing = [family for family, mean in means.items() if mean >= 0.55]
        assert passing == summary["lengths"][f"{seconds}s"]["passing_families"]
        assert len(passing) == summary["lengths"][f"{seconds}s"]["n_passing_families"]
        assert "| " + str(seconds) + "s | " + " | ".join(f"{means[f]:.4f}" for f in FAMILIES) in report
    selected = max(LENGTHS, key=lambda seconds: (
        summary["lengths"][f"{seconds}s"]["n_passing_families"],
        summary["lengths"][f"{seconds}s"]["unweighted_mean_of_family_means"],
        -seconds))
    assert f"{selected}s" == summary["selected_length"]
    assert summary["selected_length_advance"] == (
        summary["lengths"][f"{selected}s"]["n_passing_families"] >= 3)
    print("PASS: 160 unique GPU-balanced jobs, subject means, report rows, fixed common-length selection")
    print("selected:", summary["selected_length"], "passing families:",
          summary["lengths"][summary["selected_length"]]["n_passing_families"])
    for family in FAMILIES:
        paired = summary["families"][family]["paired_vs_4s"]
        print(family, "8s_minus_4s", round(paired["8s_minus_4s"]["mean"], 4),
              "16s_minus_4s", round(paired["16s_minus_4s"]["mean"], 4))


if __name__ == "__main__":
    main()
