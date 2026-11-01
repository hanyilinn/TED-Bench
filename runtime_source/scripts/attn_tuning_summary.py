#!/usr/bin/env python3
"""Compare the AttnSleep tuning-control arms against the frozen recipe.

Reads the headline clean cells (the AttnSleep baseline, lr=1e-3) and each arm's
``clean[AttnSleep][frozen_clean]`` macro-F1, fold by fold, and prints the table
the pilot's go/no-go decision is made on.

Why fold-by-fold rather than arm means: the arms and the baseline are the same
folds, the same seed and the same recipe except for the learning rate, so the
comparison is paired and the per-fold delta is the quantity that matters.  An
arm mean alone can look like a gain while every fold moves the other way, and
with ten folds (and thirty) that is exactly the failure this table is meant to
make impossible to miss.

The baseline comes from the *headline* result tree, not from a re-run: a re-run
would be the same numbers under a second set of filenames and would invite the
reader to treat the original as one arm among several.

Usage:
    python scripts/attn_tuning_summary.py [--arms lr3e-4 lr1e-4]
                                          [--base-root results_sleep_artifact_eval_v1]
                                          [--tuning-root tuning_attnsleep]
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from pathlib import Path

REGIMES = (("sleepedf78", "subject_wise", "EDF"), ("mass_ss3", "subject_wise", "MASS"))
CLF = "AttnSleep"
REFERENCE = {"EDF": 0.750, "MASS": None}  # AttnSleep Sleep-EDF-78 macro-F1, published


def _clean_macro_f1(manifest: Path) -> float | None:
    try:
        m = json.loads(manifest.read_text())
    except Exception:
        return None
    cell = (m.get("clean") or {}).get(CLF, {}).get("frozen_clean")
    if not isinstance(cell, dict) or "macro_f1" not in cell:
        return None
    return float(cell["macro_f1"])


def _by_split(root: Path, dataset: str, paradigm: str) -> dict:
    """{split: clean macro-F1} from one results root.

    `root` must already include the pipeline-revision directory: the primitive
    globs `root/{dataset}/{paradigm}/{split}/manifest.json` and nothing deeper.
    """
    out = {}
    for path in glob.glob(str(root / dataset / paradigm / "*" / "manifest.json")):
        value = _clean_macro_f1(Path(path))
        if value is not None:
            out[Path(path).parent.name] = value
    return out


def _arm_root(arm_dir: Path, revision: str) -> Path:
    """Where an arm's manifests actually live.

    This exists because the two sides of the comparison have different shapes
    and the same glob was used on both.  The headline root IS the revision
    directory (`--base-root` = results_sleep_artifact_eval_v1), while an arm
    root is a *parent* of it, because the queue passes
    `--save-dir "$RESULT_BASE/results_sleep_artifact_eval_v1"`.  Globbing the
    arm root directly therefore looked one level too shallow and returned
    nothing -- silently, as "no arm manifests yet", which is the same sentence
    the first, genuinely-empty pilot run printed.  A message that reads
    identically for "nothing ran" and "I cannot see what ran" is worse than no
    message, so the arms are now resolved explicitly.
    """
    nested = arm_dir / revision
    return nested if nested.is_dir() else arm_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["lr3e-4", "lr1e-4"])
    ap.add_argument("--base-root", default="results_sleep_artifact_eval_v1")
    ap.add_argument("--tuning-root", default="tuning_attnsleep")
    ap.add_argument("--arm-revision", default="results_sleep_artifact_eval_v1",
                    help="the pipeline-revision directory nested under each arm "
                         "root (see _arm_root); harmless when an arm root has no "
                         "such directory")
    args = ap.parse_args()

    rc = 0
    for dataset, paradigm, label in REGIMES:
        base = _by_split(Path(args.base_root), dataset, paradigm)
        arms = {a: _by_split(_arm_root(Path(args.tuning_root) / a, args.arm_revision),
                             dataset, paradigm)
                for a in args.arms}
        arm_splits: set = set()
        for values in arms.values():
            arm_splits |= set(values)
        splits = sorted(set(base) & arm_splits)
        if not splits:
            print(f"\n{label}: no arm manifests for {dataset}/{paradigm}")
            # Distinguish the two cases that used to read identically.  If any
            # manifest exists anywhere under an arm root, the layout is not what
            # this script assumes and that is a bug here, not an empty run.
            stray = glob.glob(str(Path(args.tuning_root) / "*" / "**" / "manifest.json"),
                              recursive=True)
            if stray:
                print(f"  but {len(stray)} manifest(s) DO exist under "
                      f"{args.tuning_root}, e.g. {stray[0]}")
                print(f"  -> layout mismatch in this script, not an empty run "
                      f"(expected <arm>/{args.arm_revision}/{dataset}/{paradigm}/<split>/)")
            else:
                print("  (no arm manifest anywhere -- the arms really are empty)")
            rc = 1
            continue

        ref = REFERENCE.get(label)
        head = f"\n{label} subject_wise -- AttnSleep clean macro-F1"
        if ref:
            head += f"   (published {ref:.3f})"
        print(head)
        cols = ["baseline"] + list(args.arms)
        print("  " + "split".ljust(9) + "".join(c.rjust(12) for c in cols)
              + "".join(f"{c + ' d':>12}" for c in args.arms))
        for split in splits:
            row = f"  {split.ljust(9)}{base[split]:12.4f}"
            for a in args.arms:
                v = arms[a].get(split)
                row += f"{v:12.4f}" if v is not None else f"{'--':>12}"
            for a in args.arms:
                v = arms[a].get(split)
                row += f"{v - base[split]:+12.4f}" if v is not None else f"{'--':>12}"
            print(row)

        b_mean = st.mean(base[s] for s in splits)
        print(f"  {'MEAN'.ljust(9)}{b_mean:12.4f}", end="")
        for a in args.arms:
            vals = [arms[a][s] for s in splits if s in arms[a]]
            print(f"{st.mean(vals):12.4f}" if vals else f"{'--':>12}", end="")
        for a in args.arms:
            deltas = [arms[a][s] - base[s] for s in splits if s in arms[a]]
            if deltas:
                n_up = sum(1 for d in deltas if d > 0)
                print(f"{st.mean(deltas):+8.4f} {n_up}/{len(deltas)} up", end="")
            else:
                print(f"{'--':>12}", end="")
        print()

        if ref:
            gap = ref - b_mean
            print(f"  baseline is {gap * 100:+.2f} pp from the published value"
                  f" (published - ours); a control that closes it to within ~1 pp"
                  f" is a tuning defect, not a decoder limitation")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
