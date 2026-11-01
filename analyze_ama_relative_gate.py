#!/usr/bin/env python3
"""Analyze AMA-relative gate results at the subject-session part level.

The evaluator writes one row per trial and signal band.  Trial rows belong to
the same subject-session part, so this program first averages them within part
and runs every inferential test over parts (not EEG windows and not individual
trials).  Its four precommitted one-sided tests are:

* AMA-good identity CC(1--50 Hz) > blind control;
* AMA-good identity CC(1--50 Hz) > random control;
* AMA-good 0-dB EMG SNR improvement(1--50 Hz) > blind control;
* AMA-good 0-dB EMG SNR improvement(1--50 Hz) > random control.

Holm correction covers all four.  A development candidate advances only if all
four corrected tests pass *and* its median 1--50-Hz SNR improvement is positive
relative to raw noisy (whose value is zero by definition).  This conservative
rule is frozen before test partition readout.  If it fails, no downstream
classifier readout should be presented as a selected confirmation.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _holm(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    out = [0.0] * n
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (n - rank) * pvals[i])
        out[i] = min(1.0, running)
    return out


def _wilcoxon_greater(delta: np.ndarray) -> float:
    from scipy.stats import wilcoxon
    if len(delta) < 3 or np.allclose(delta, 0.0):
        return 1.0
    try:
        return float(wilcoxon(delta, alternative="greater", zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def _read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _aggregate(rows: list[dict], kind: str, tag: str, metric: str) -> dict[int, float]:
    vals: dict[int, list[float]] = {}
    for r in rows:
        if r["kind"] != kind or r["tag"] != tag or r["band"] != "eeg1_50":
            continue
        vals.setdefault(int(r["part"]), []).append(float(r[metric]))
    return {p: float(np.mean(v)) for p, v in vals.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--blind", required=True)
    ap.add_argument("--random", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"[ama-analyze] refusing to overwrite: {args.out}")
    rows = _read(args.input)
    if not rows:
        raise SystemExit("[ama-analyze] empty input")
    protocols = {r["protocol_sha256"] for r in rows}
    parts = sorted({int(r["part"]) for r in rows})
    partitions = {r["partition"] for r in rows}
    if len(protocols) != 1 or len(partitions) != 1:
        raise SystemExit("[ama-analyze] input mixes protocol IDs or partitions")

    tests = []
    for kind, metric, label in (
        ("identity", "CC", "identity_CC_eeg1_50"),
        ("denoised", "SNR_improvement", "denoised_SNRimp_eeg1_50"),
    ):
        cand = _aggregate(rows, kind, args.candidate, metric)
        for control_name, control_tag in (("blind", args.blind), ("random", args.random)):
            ctrl = _aggregate(rows, kind, control_tag, metric)
            common = sorted(set(cand) & set(ctrl))
            if set(common) != set(parts):
                raise SystemExit(
                    f"[ama-analyze] missing paired part(s) for {label}/{control_name}: "
                    f"have={len(common)}, expected={len(parts)}")
            delta = np.asarray([cand[p] - ctrl[p] for p in common], dtype=float)
            tests.append({
                "endpoint": label,
                "control": control_name,
                "n_parts": len(common),
                "mean_delta": float(np.mean(delta)),
                "median_delta": float(np.median(delta)),
                "p_one_sided_greater": _wilcoxon_greater(delta),
                "candidate_part_values": {str(p): cand[p] for p in common},
                "control_part_values": {str(p): ctrl[p] for p in common},
            })
    adj = _holm([t["p_one_sided_greater"] for t in tests])
    for t, q in zip(tests, adj):
        t["p_holm_4"] = q
        t["passes_pairwise"] = bool(t["mean_delta"] > 0 and q < 0.05)

    cand_imp = _aggregate(rows, "denoised", args.candidate, "SNR_improvement")
    if set(cand_imp) != set(parts):
        raise SystemExit("[ama-analyze] candidate denoised SNR rows incomplete")
    abs_median = float(np.median(list(cand_imp.values())))
    decision = bool(all(t["passes_pairwise"] for t in tests) and abs_median > 0)
    output = {
        "input": str(args.input),
        "protocol_sha256": next(iter(protocols)),
        "partition": next(iter(partitions)),
        "unit_of_inference": "subject-session dependent part; trial means within part",
        "candidate": args.candidate,
        "controls": {"blind": args.blind, "random": args.random},
        "primary_band": "eeg1_50",
        "n_parts": len(parts),
        "tests": tests,
        "candidate_median_denoised_SNRimprovement_eeg1_50": abs_median,
        "development_gate_pass": decision,
        "decision_rule": (
            "all four Holm-adjusted paired candidate>control tests pass with "
            "positive mean delta, and candidate median SNR improvement > 0"
        ),
        "next_action": (
            "May perform one held-out test signal confirmation and predeclared "
            "classifier readout" if decision else
            "Do not select this candidate for classifier readout; report the "
            "negative development mechanism test."
        ),
        "scope_limit": (
            "SEED dependent trial-held-out EMG/EEGDnet target-domain FT; not "
            "a cross-subject/cross-session or full-AMA result."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    print(f"[ama-analyze] partition={output['partition']} n_parts={len(parts)}")
    for t in tests:
        print(f"{t['endpoint']:31s} > {t['control']:6s} "
              f"mean={t['mean_delta']:+.6f} median={t['median_delta']:+.6f} "
              f"p={t['p_one_sided_greater']:.4g} q={t['p_holm_4']:.4g} "
              f"pass={t['passes_pairwise']}")
    print(f"candidate median SNR_imp={abs_median:+.6f}; gate_pass={decision}")
    print(f"[ama-analyze] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
