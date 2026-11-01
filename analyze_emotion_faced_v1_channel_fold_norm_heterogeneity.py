#!/usr/bin/env python3
"""Participant-paired descriptive heterogeneity of FACED channel normalization."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np


PLAN_ID = "emotion_faced_v1_channel_fold_norm_heterogeneity_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_atomic(path: Path, content: str) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def run(args: argparse.Namespace) -> None:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    result = json.loads(args.result.read_text(encoding="utf-8"))
    control = json.loads(args.control.read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    if (plan.get("plan_id") != PLAN_ID or plan.get("confirmation_access") is not False
            or plan.get("reserve_access") is not False
            or audit.get("advance") is not False
            or audit["input_sha256"]["result"] != digest(args.result)
            or audit["input_sha256"]["control"] != digest(args.control)):
        raise RuntimeError("frozen plan or copied source audit mismatch")
    if result.get("n_complete") != 68 or result.get("n_ineligible") != 12:
        raise RuntimeError("incomplete or unexpected development screen")
    control_rows = {(r["family"], r["subject"]): r for r in control["subjects"]}
    if len(control_rows) != 80:
        raise RuntimeError("archived hard-control coverage mismatch")
    rng = np.random.default_rng(int(plan["seed"]))
    family_summary = {}
    for family in FAMILIES:
        subject_scores = result["families"][family]["subjects"]
        sids = sorted(subject_scores)
        if len(sids) != (18 if family.startswith("V_") else 16):
            raise RuntimeError("family eligibility mismatch")
        deltas = np.asarray([subject_scores[sid]["channel_norm_macro_f1"]
                             - control_rows[(family, sid)]["macro_f1"]["2"]
                             for sid in sids], dtype=np.float64)
        for sid, delta in zip(sids, deltas):
            if abs(delta - subject_scores[sid]["paired_delta"]) > 1e-12:
                raise RuntimeError("participant paired delta mismatch")
        if abs(float(deltas.mean()) - result["families"][family]["paired_delta_mean"]) > 1e-12:
            raise RuntimeError("family mean mismatch")
        n = len(deltas)
        indices = rng.integers(0, n, size=(20000, n))
        boot_means = deltas[indices].mean(axis=1)
        loo = [(float(deltas.sum()) - float(deltas[i])) / (n - 1) for i in range(n)]
        family_summary[family] = {
            "n_subjects": n,
            "mean_paired_delta": float(deltas.mean()),
            "median_paired_delta": float(np.median(deltas)),
            "sd_paired_delta_sample": float(np.std(deltas, ddof=1)),
            "positive_subjects": int(np.count_nonzero(deltas > 0)),
            "zero_subjects": int(np.count_nonzero(deltas == 0)),
            "negative_subjects": int(np.count_nonzero(deltas < 0)),
            "bootstrap_95ci_descriptive": [float(x) for x in np.quantile(boot_means, [0.025, 0.975])],
            "leave_one_subject_out_mean_range": [min(loo), max(loo)],
            "largest_gain": {"subject": sids[int(np.argmax(deltas))],
                             "paired_delta": float(np.max(deltas))},
            "largest_loss": {"subject": sids[int(np.argmin(deltas))],
                             "paired_delta": float(np.min(deltas))},
        }
    output = {
        "plan_id": PLAN_ID, "stage": "post-outcome FACED development-only descriptive heterogeneity",
        "family_summary": family_summary,
        "resamples": 20000, "rng_seed": int(plan["seed"]),
        "numpy_version": np.__version__,
        "input_sha256": {"plan": digest(args.plan), "result": digest(args.result),
                         "control": digest(args.control), "audit": digest(args.audit)},
        "confirmation_access": False, "reserve_access": False,
        "strict_clean_gate_change": False,
        "interpretation_limit": "Repeatedly examined development data; bootstrap intervals and leave-one-out ranges are exploratory sensitivity summaries, not independent confirmation or multiplicity-controlled tests."
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_atomic(args.output_root / "summary.json", json.dumps(output, indent=2) + "\n")
    table = ["| Family | n | Paired mean | Descriptive 95% bootstrap interval | Positive subjects | LOO mean range |",
             "|---|---:|---:|---:|---:|---:|"]
    for family in FAMILIES:
        row = family_summary[family]
        ci = row["bootstrap_95ci_descriptive"]
        loo = row["leave_one_subject_out_mean_range"]
        table.append(f"| {family} | {row['n_subjects']} | {row['mean_paired_delta']:+.4f} | "
                     f"[{ci[0]:+.4f}, {ci[1]:+.4f}] | {row['positive_subjects']}/{row['n_subjects']} | "
                     f"[{loo[0]:+.4f}, {loo[1]:+.4f}] |")
    vdc = family_summary["V_DC"]
    report = ("# FACED channel-normalization paired-effect heterogeneity (exploratory development)\n\n"
              "This post-outcome sensitivity analysis uses all four V/A × decoder families, the same eligible "
              "development participants, and archived 2× global-z controls. The independent unit is a participant. "
              "No new EEG or labels were opened and no model was retrained. The seed and metrics were fixed in the "
              "[diagnostic plan](../../../emotion_faced_v1_channel_fold_norm_heterogeneity_plan_20260927.json) "
              "before this aggregation; the original model comparison had already been inspected.\n\n"
              + "\n".join(table) + "\n\n"
              + f"V×DeepConvNet has mean gain {vdc['mean_paired_delta']:+.4f}; its largest participant "
              + f"gain is {vdc['largest_gain']['paired_delta']:+.4f} ({vdc['largest_gain']['subject']}) and "
              + f"largest loss is {vdc['largest_loss']['paired_delta']:+.4f} ({vdc['largest_loss']['subject']}). "
              "The leave-one-participant-out range tests whether one observation alone reverses the *descriptive* "
              "mean direction. Neither a positive bootstrap interval nor a stable direction would validate the "
              "selection of this family after many development experiments.\n\n"
              "The prespecified common-setting clean prerequisite remains **0/4**, and the 40 FACED confirmation "
              "and 30 reserve participants remain unopened. No denoising or external-validation claim follows. "
              "The complete per-family descriptives and input hashes are in `summary.json`.\n\n"
              "The unit-of-analysis and selective-reporting safeguards follow [Kassis et al., *Scientific Agent "
              "Skills* (2026), arXiv:2609.00065](https://arxiv.org/abs/2609.00065); this workflow citation is "
              "not evidence of an EEG effect. Human author verification is pending.\n")
    write_atomic(args.output_root / "REPORT.md", report)
    print(json.dumps({family: family_summary[family]["mean_paired_delta"] for family in FAMILIES}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    base = Path("paper_outputs/emotion_faced_v1_development_diagnosis_20260926")
    p.add_argument("--plan", type=Path, default=Path("emotion_faced_v1_channel_fold_norm_heterogeneity_plan_20260927.json"))
    p.add_argument("--result", type=Path, default=base / "channel_fold_norm_dev_20260927/summary.json")
    p.add_argument("--control", type=Path, default=base / "epoch_curve_dev_20260927/summary.json")
    p.add_argument("--audit", type=Path, default=base / "channel_fold_norm_dev_20260927/LOCAL_AUDIT.json")
    p.add_argument("--output-root", type=Path, default=base / "channel_fold_norm_heterogeneity_20260927")
    run(p.parse_args())
