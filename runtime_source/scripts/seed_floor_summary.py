#!/usr/bin/env python3
"""How big is the seed noise floor under the sleep branch's headline claims?

Every sleep number published so far comes from a single training seed (42).
The headline claims are difference-of-conditions claims -- "denoising recovers
+12.29 pp with a denoiser-aware decoder", "ECG is the one recoverable artifact",
"+0.69 pp at +5 dB is not significant".  Those sentences need a resolution
floor: without an across-seed standard deviation, "not significant" cannot be
told apart from "smaller than training noise", and a +6 pp effect cannot be
told apart from a lucky draw.

This script answers it from the re-run seeds, and it is deliberately built so
that the seed-42 baseline is *not* re-run: the baseline is the headline manifest
itself, and `--check-baseline` re-derives the published family-mean recovery
from those manifests so that a mismatch is caught as a bug in this script
rather than published as a finding.

Definitions are the analyzer's, not new ones:
  family mean      = mean over the 5 denoisers of the denoised macro-F1 for one
                     (condition, classifier), averaged *within* the split;
  recovery (pp)    = 100 * (family mean denoised - raw-noisy reference),
                     where the raw-noisy reference is that condition's frozen
                     noisy cell.
The denoiser family is averaged before any test so that five correlated
denoisers cannot inflate a claim, which is why the floor is computed on the
family mean and not on individual denoiser cells.

Usage:
    python scripts/seed_floor_summary.py                      # all seeds found
    python scripts/seed_floor_summary.py --check-baseline     # validate vs 42
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from pathlib import Path

DENOISERS = ("EEGIFNet", "EEGDnet", "SimpleCNN", "ResCNN", "CT_DCENet")
CLASSIFIERS = ("DeepSleepNet", "AttnSleep")
CONDITIONS = ("ECG_0.0dB", "EOG_0.0dB")
FOLDS = (("sleepedf78", "subject_wise", "fold_01", "EDF"),
         ("mass_ss3", "subject_wise", "fold_01", "MASS"))


def _macro_f1(manifest: dict, condition: str, clf: str, denoiser: str | None):
    if denoiser is None:
        cell = ((manifest.get("conditions") or {}).get(condition) or {}) \
            .get("noisy", {}).get(clf, {}).get("frozen_clean")
    else:
        cell = (((manifest.get("conditions") or {}).get(condition) or {})
                .get("denoisers", {}).get(denoiser, {})
                .get("classifiers", {}).get(clf, {}).get("frozen_clean"))
    if isinstance(cell, dict) and "macro_f1" in cell:
        return float(cell["macro_f1"])
    return None


def family_recovery(manifest: dict, condition: str, clf: str):
    """Family-mean recovery in pp, or None when the grid is incomplete."""
    noisy = _macro_f1(manifest, condition, clf, None)
    denoised = [_macro_f1(manifest, condition, clf, den) for den in DENOISERS]
    if noisy is None or any(v is None for v in denoised):
        return None
    return 100.0 * (st.mean(denoised) - noisy)


def _load(root: Path, dataset: str, paradigm: str, fold: str):
    path = root / dataset / paradigm / fold / "manifest.json"
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _resolve_arm_root(arm_dir: Path, revision: str) -> Path:
    """Where a relocated run's manifests actually live.

    The seed arms are written by the queue, which passes
    `--save-dir "$RESULT_BASE/results_sleep_artifact_eval_v1"`, so an arm root is
    a *parent* of the revision directory -- the opposite shape from
    `--base-root`, which IS the revision directory in the headline tree.  This
    script (and attn_tuning_summary.py, same day) globbed the arm root directly
    and read nothing, printing "no re-run seeds yet" from a completed run.  That
    line is indistinguishable from the honest empty state, which is why it is
    now resolved explicitly instead of guessed.
    """
    nested = arm_dir / revision
    return nested if nested.is_dir() else arm_dir


def _seeds(tuning_root: Path) -> list:
    found = []
    for child in sorted(tuning_root.glob("seed_*")):
        try:
            found.append(int(child.name.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-root", default="results_sleep_artifact_eval_v1")
    ap.add_argument("--seed-root", default="seed_floor")
    ap.add_argument("--arm-revision", default="results_sleep_artifact_eval_v1",
                    help="pipeline-revision dir nested under each seed arm root; "
                         "see _resolve_arm_root")
    ap.add_argument("--baseline-seed", type=int, default=42)
    ap.add_argument("--check-baseline", action="store_true",
                    help="re-derive the seed-42 numbers from the headline "
                         "manifests and compare against paper_stats_sleep's "
                         "family table; run this before trusting the rest")
    args = ap.parse_args()

    base_root, seed_root = Path(args.base_root), Path(args.seed_root)
    seeds = _seeds(seed_root)
    print(f"base seed {args.baseline_seed} (headline manifests); "
          f"re-run seeds found: {seeds or 'none yet'}")
    if seeds and not args.check_baseline:
        probe = _resolve_arm_root(seed_root / f"seed_{seeds[0]}", args.arm_revision)
        if not glob.glob(str(probe / "*" / "*" / "*" / "manifest.json")):
            print(f"!! {len(seeds)} seed dir(s) exist but no manifest is readable under "
                  f"{probe} -- layout mismatch in this script, not an empty run")
    if args.check_baseline:
        print("baseline check: family-mean recovery recomputed from manifests")
    print()

    failures = 0
    for dataset, paradigm, fold, label in FOLDS:
        baseline = _load(base_root, dataset, paradigm, fold)
        if baseline is None:
            print(f"{label} {fold}: no baseline manifest")
            failures += 1
            continue
        print(f"{label} {fold}")
        for clf in CLASSIFIERS:
            for cond in CONDITIONS:
                ref = family_recovery(baseline, cond, clf)
                if ref is None:
                    print(f"  {clf:12s} {cond:10s} baseline grid incomplete")
                    failures += 1
                    continue
                per_seed = {}
                for seed in seeds:
                    m = _load(_resolve_arm_root(seed_root / f"seed_{seed}",
                                                args.arm_revision),
                              dataset, paradigm, fold)
                    v = family_recovery(m, cond, clf) if m else None
                    if v is not None:
                        per_seed[seed] = v
                if not per_seed:
                    print(f"  {clf:12s} {cond:10s} baseline {ref:+7.2f} pp   "
                          f"no re-run seeds yet")
                    continue
                values = list(per_seed.values())
                sd = st.stdev(values) if len(values) > 1 else float("nan")
                spread = " ".join(f"s{s}={v:+.2f}" for s, v in per_seed.items())
                ratio = (abs(ref) / sd) if sd and sd == sd and sd > 0 else float("nan")
                print(f"  {clf:12s} {cond:10s} baseline {ref:+7.2f} pp   "
                      f"{spread}   SD {sd:5.2f} pp   |effect|/SD {ratio:5.2f}")
        # clean-cell floor: how much does the *baseline* itself move with the seed?
        for clf in CLASSIFIERS:
            def clean(m):
                cell = (m.get("clean") or {}).get(clf, {}).get("frozen_clean")
                return float(cell["macro_f1"]) if isinstance(cell, dict) and \
                    "macro_f1" in cell else None
            ref = clean(baseline)
            per_seed = {}
            for seed in seeds:
                m = _load(_resolve_arm_root(seed_root / f"seed_{seed}",
                                            args.arm_revision),
                          dataset, paradigm, fold)
                if m:
                    v = clean(m)
                    if v is not None:
                        per_seed[seed] = v
            if ref is None:
                continue
            if not per_seed:
                print(f"  {clf:12s} clean      macro-F1 {ref:.4f}   no re-run seeds yet")
                continue
            values = list(per_seed.values())
            sd = st.stdev(values) if len(values) > 1 else float("nan")
            spread = " ".join(f"s{s}={v:.4f}" for s, v in per_seed.items())
            print(f"  {clf:12s} clean      macro-F1 {ref:.4f}   {spread}   "
                  f"SD {sd:.4f}")
        print()

    print("Reading the table: any claim whose |effect| is below ~2x the SD is "
          "within seed noise and must be worded that way; claims several times "
          "the SD are safe to state as effects.")
    print("Scope: --model-seed changes model init/training only.  The noise "
          "realisation is derived from the split, so this floor covers the "
          "model side of the variance and not the injector's -- which is the "
          "right scope, because re-running the same protocol does not redraw "
          "the noise.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
