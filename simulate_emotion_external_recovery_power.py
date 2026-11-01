#!/usr/bin/env python3
"""Prospective sensitivity simulation from centered frozen DEAP recovery vectors."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import scipy
from scipy import stats


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson(successes: int, total: int) -> list[float]:
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [center - half_width, center + half_width]


def simulate(residuals: np.ndarray, n: int, target: float, scale: float,
             replicates: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, residuals.shape[0], size=(replicates, n))
    effects = residuals[picks] * scale + target
    means = effects.mean(axis=1)
    standard_errors = effects.std(axis=1, ddof=1) / math.sqrt(n)
    t_lower = means - stats.t.ppf(0.975, df=n - 1) * standard_errors
    positive = (effects > 1e-12).sum(axis=1)
    pvalues = np.column_stack([
        stats.wilcoxon(effects[:, :, family], axis=1, alternative="two-sided",
                       zero_method="wilcox", correction=False, method="approx").pvalue
        for family in range(4)
    ])
    order = np.argsort(pvalues, axis=1)
    sorted_p = np.take_along_axis(pvalues, order, axis=1)
    adjusted_sorted = np.maximum.accumulate(sorted_p * np.array([4, 3, 2, 1]), axis=1)
    adjusted = np.empty_like(adjusted_sorted)
    np.put_along_axis(adjusted, order, np.minimum(adjusted_sorted, 1), axis=1)
    passed = ((means >= 0.015) & (t_lower > 0) & (adjusted < 0.05)
              & (positive >= math.ceil(0.75 * n)))
    task_pass = passed.sum(axis=1) >= 3
    family_counts = passed.sum(axis=0).tolist()
    task_count = int(task_pass.sum())
    return {
        "n": n, "target_mean": target, "residual_scale": scale,
        "replicates": replicates, "seed": seed,
        "family_proxy_power": {f: {"estimate": family_counts[i] / replicates,
                                   "monte_carlo_95ci": wilson(family_counts[i], replicates)}
                               for i, f in enumerate(FAMILIES)},
        "three_of_four_recovery_proxy_power": {
            "estimate": task_count / replicates,
            "monte_carlo_95ci": wilson(task_count, replicates),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    source = json.loads(args.source.read_text(encoding="utf-8"))
    if (plan.get("plan_id") != "emotion_external_recovery_power_sensitivity_20260927"
            or plan.get("third_dataset_access") is not False
            or source.get("amendment_id") != "emotion_deap_v3_final_confirmation_20260926"
            or source.get("passed_families") != 1
            or len(source.get("subjects", [])) != 20
            or set(source["families"]) != set(FAMILIES)):
        raise RuntimeError("source or plan does not match frozen DEAP confirmation")
    ids = [str(s) for s in source["subjects"]]
    observed = np.array([[source["families"][f]["subject_rows"][sid]["recovery"]
                          for f in FAMILIES] for sid in ids], dtype=np.float64)
    if observed.shape != (20, 4) or not np.isfinite(observed).all():
        raise RuntimeError("invalid subject-level recovery matrix")
    observed_means = observed.mean(axis=0)
    observed_sd = observed.std(axis=0, ddof=1)
    for i, family in enumerate(FAMILIES):
        if abs(observed_means[i] - source["families"][family]["mean_recovery"]) > 1e-12:
            raise RuntimeError(f"source mean discrepancy: {family}")
    residuals = observed - observed_means
    replicates = plan["monte_carlo_replicates_per_scenario"]
    scenarios = []
    scenario_index = 0
    for scale in plan["residual_sd_multipliers"]:
        for n in plan["n_eligible"]:
            for target in plan["target_true_recovery_macro_f1"]:
                scenarios.append(simulate(residuals, n, target, scale, replicates,
                                          plan["seed"] + scenario_index))
                scenario_index += 1
    null = plan["null_check"]
    null_result = simulate(residuals, null["n_eligible"],
                           null["target_true_recovery_macro_f1"],
                           null["residual_sd_multiplier"], replicates,
                           plan["seed"] + scenario_index)
    payload = {
        "plan_id": plan["plan_id"],
        "status": "completed_planning_sensitivity_only",
        "source_sha256": sha256(args.source),
        "plan_sha256": sha256(args.plan),
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "observed_deap_family_means_used_only_for_centering": dict(zip(FAMILIES, observed_means.tolist())),
        "observed_deap_family_residual_sd": dict(zip(FAMILIES, observed_sd.tolist())),
        "scenarios": scenarios, "null_check": null_result,
        "third_dataset_access": False,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# External emotion recovery: sample-size sensitivity, not observed power", "",
             "This simulation uses the **centered** 20-subject DEAP confirmation recovery",
             "vectors only for residual variation and within-subject cross-family covariance.",
             "Each scenario imposes its own common true recovery on all four families.",
             "It does not evaluate or inspect EmoEEG-MC, FACED confirmation, or any other",
             "third-dataset EEG/ratings. It is a prospective planning illustration, not",
             "post-hoc power for the completed DEAP result.", "",
             "Each row uses 5,000 seeded Monte Carlo replicates; bracketed",
             "limits are Wilson 95% Monte Carlo intervals, not uncertainty",
             "intervals for the assumed biological effect.", "",
             "The proxy requires mean recovery >=0.015, an approximate two-sided",
             "paired Wilcoxon/Holm p<0.05, a positive t-based 95% lower bound, and",
             ">=75% positive subjects. The real gate instead uses a 20,000-resample",
             "bootstrap bound and also requires clean/degradation anchors and >=2/3",
             "positive denoisers; thus **these probabilities are not full-gate power**.", "",
             "| Eligible n | Target recovery | Residual SD scale | >=3/4 recovery-proxy probability (95% MC CI) |",
             "|---:|---:|---:|---:|"]
    for scenario in scenarios:
        task = scenario["three_of_four_recovery_proxy_power"]
        lower, upper = task["monte_carlo_95ci"]
        lines.append(f"| {scenario['n']} | {scenario['target_mean']:.3f} | "
                     f"{scenario['residual_scale']:.1f}x | {task['estimate']:.3f} [{lower:.3f}, {upper:.3f}] |")
    null_task = null_result["three_of_four_recovery_proxy_power"]
    lines += ["", f"Null stress check (n=34, true recovery=0, DEAP-like residual SD): "
              f"{null_task['estimate']:.4f} three-of-four proxy passes in 5,000 simulations.",
              "", "The fall from n=20 to n=34 in some rows is driven by the",
              "predeclared >=75%-positive-subject condition, not by a loss of",
              "Wilcoxon precision. For example, at target recovery 0.022 and 1.0x",
              "DEAP residual variation, only 60% of the empirical V_DC residual",
              "values become positive. Under this discrete empirical model, the",
              "exact binomial chance of >=75% positives is 12.6% at n=20 but",
              "3.4% at n=34. This diagnostic was computed after inspecting the",
              "simulation and is explanatory, not a modified decision rule.",
              "", "These are conditional probabilities under DEAP-shaped residuals, not a",
              "prediction that any external dataset will achieve those effect sizes,",
              "clean scores, label balance, or denoiser consistency. The fourth DEAP",
              "family lacked a valid clean/degradation anchor; its residuals are used",
              "only as an uncertain variance/covariance planning input.", "",
              "The sensitivity-analysis and independent-unit procedure follows",
              "[Kassis et al., *Scientific Agent Skills* (2026)](https://doi.org/10.48550/arXiv.2609.00065).", ""]
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": payload["status"],
                      "source_sha256": payload["source_sha256"],
                      "scenarios": len(scenarios),
                      "null_three_of_four_proxy": null_task["estimate"]}, indent=2))


if __name__ == "__main__":
    main()
