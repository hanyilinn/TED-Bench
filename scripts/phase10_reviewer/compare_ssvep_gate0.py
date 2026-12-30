"""Paired SSVEP Gate-0 comparison using the v2.1 deep decoder leaderboard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase9_snr10_v21"))
from aggregate_v21_benchmark import ARTIFACTS, COMP_SNRS, SNR_10, _extract_unit, bootstrap_ci

BASE = "track2_ft_snr10_cleanreg"
SUBJECTS = tuple(f"S{i:02d}" for i in range(1, 36))


def read_metrics(path: Path, fixed: bool):
    """Require complete, comparable decoder panels before using the v2.1 reducer."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["status"] != "complete" or data["subject"] != path.stem
            or data["model"] != path.parent.name
            or data.get("ssvep_no_double_resample", fixed) != fixed):
        raise ValueError(f"Inconsistent shard or sampling mode: {path}")

    def panel(scores):
        return {k for k in scores if k.startswith(("frozen_clean/", "noise_augmented/"))
                and "FBCCA" not in k}

    decoders = panel(data["clean"])
    if panel(data["clean_preservation"]["metrics"]) != decoders:
        raise ValueError(f"Clean decoder mismatch in {path}")
    for group, artifacts, grid in (("inband_8_80", ARTIFACTS, SNR_10),
                                   ("composite_inband_8_80", ("EOG+EMG",), COMP_SNRS)):
        for art in artifacts:
            for snr in grid:
                key = f"{art}_{snr:.1f}dB"
                entry = data[group].get(key, {})
                if not decoders or any(panel(entry.get(k, {})) != decoders for k in ("noisy", "denoised")):
                    raise ValueError(f"Incomplete {key} in {path}")

    result = {}
    for protocol in ("P1", "P2"):
        unit = _extract_unit("ssvep_deep", data, protocol)
        if unit is None:
            raise ValueError(f"Missing {protocol} scores in {path}")
        result[protocol] = {"gain": unit["gain_mean"], "clean": unit["clean_delta"],
                            "composite": unit["comp_gain"], **unit["by_art_gain"]}
        if not np.isfinite(list(result[protocol].values())).all():
            raise ValueError(f"Nonfinite {protocol} scores in {path}")
    return result, decoders


def paired_stats(pairs):
    base, fixed = np.asarray(pairs, dtype=float).T
    # Remove floating-point subtraction noise from ties and the 1 pp boundary.
    delta = np.round(fixed - base, 12)
    p = float(wilcoxon(delta, alternative="two-sided").pvalue) if np.any(delta) else 1.0
    return dict(baseline_pp=float(base.mean()), fixed_pp=float(fixed.mean()),
                delta_pp=round(float(delta.mean()), 12), p=p,
                ci95_pp=bootstrap_ci(delta, n_boot=5000, seed=42))


def compare_model(baseline_dir, fixed_dir, model):
    pairs = {}
    panel = None
    for subject in SUBJECTS:
        relative = Path(model) / f"{subject}.json"
        base, before = read_metrics(baseline_dir / relative, False)
        fixed, after = read_metrics(fixed_dir / relative, True)
        if before != after or (panel is not None and before != panel):
            raise ValueError(f"Decoder panel changed at {relative}")
        panel = before
        for protocol, values in base.items():
            for metric, value in values.items():
                pairs.setdefault(f"{protocol}_{metric}", []).append((value, fixed[protocol][metric]))
    return {key: paired_stats(values) for key, values in pairs.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtb-root", type=Path, default=ROOT)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--fixed-dir", type=Path)
    parser.add_argument("--models", default="DenoFlow_1D,Diff_ADN")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args(argv)
    runs = args.mtb_root / "runs" / "phase9_snr10_v21"
    baseline = args.baseline_dir or runs / BASE / "ssvep_ssvep_bench"
    fixed = args.fixed_dir or runs / (BASE + "_ssvep_fix256") / "ssvep_ssvep_bench"
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models or baseline.resolve() == fixed.resolve():
        parser.error("Specify models and two distinct shard directories")
    results = {m: compare_model(baseline, fixed, m) for m in models}
    improved = any(stats["P1_gain"]["delta_pp"] > 1.0 for stats in results.values())
    decision = "BRANCH_A" if improved else "BRANCH_B"
    print("Deep decoders | 35 paired subjects | fixed minus baseline (pp) | two-sided Wilcoxon")
    print(f"{'Model':16} {'Metric':14} {'Base':>8} {'Fixed':>8} {'Delta':>8} {'95% bootstrap CI':>21} {'p':>10}")
    for model, stats in results.items():
        for key, s in stats.items():
            lo, hi = s["ci95_pp"]
            print(f"{model:16} {key:14} {s['baseline_pp']:8.3f} {s['fixed_pp']:8.3f} "
                  f"{s['delta_pp']:+8.3f} [{lo:+8.3f}, {hi:+8.3f}] {s['p']:10.4g}")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("x", encoding="utf-8") as handle:
            json.dump(dict(n=len(SUBJECTS), models=results, decision=decision), handle, indent=2)
    print(f"DECISION: {decision}")


if __name__ == "__main__":
    main()
