"""Paired DenoFlow effects on the original v2.1 P1 and P2 decoder panels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from stage23_common import (ARTIFACTS, BASE, COMPOSITE, SINGLES, SSVEP_ONLY, TASK_META,
                            VARIANTS, add_paths, paired, paths, report)
from aggregate_v21_benchmark import _extract_unit

METRICS = ("gain", "clean preservation", "composite", *ARTIFACTS)
REFERENCES = {"R0": "DenoFlow_MC", "R1": "DenoFlow_1D"}


def sources(args, task, folder):
    for label, model in REFERENCES.items():
        yield label, model, args.history / BASE / folder / model
    if task == "sleep":
        return
    for name in VARIANTS:
        if task == "ssvep" or name not in SSVEP_ONLY:
            yield name.split("_")[0], name, args.out_dir / "ablation_denoflow" / name / folder
    if task == "ssvep":
        fixed = args.fixed_dir or args.history / (BASE + "_ssvep_fix256") / folder
        yield "A6", "DenoFlow_1D", fixed / "DenoFlow_1D"


def read_unit(path, task_key, model, fixed):
    d = json.loads(path.read_text(encoding="utf-8"))
    if (d["status"] != "complete" or d["model"] != model
            or d["fold" if task_key == "sleep" else "subject"] != path.stem):
        raise ValueError(f"Wrong shard identity at {path}")
    ss = task_key == "ssvep_deep"
    if ss and d.get("ssvep_no_double_resample", False) != fixed:
        raise ValueError(f"Unexpected sampling mode at {path}")
    scores = d["paradigms"]["cross_session"] if task_key == "mi" else d
    clean = scores["clean"]
    pres = scores["clean_preservation"]
    if ss:
        pres = pres["metrics"]
    panel = set(clean)
    if ss:
        panel = {k for k in panel if "FBCCA" not in k}
    metric = "macro_f1" if task_key in ("sleep", "emotion") else "balanced_accuracy"
    if task_key == "emotion" and len(panel) != 8:
        raise ValueError(f"Missing DEAP arms at {path}")
    if ss and panel != {"frozen_clean/none/CNNFormer", "frozen_clean/none/SSVEPformer",
                        "noise_augmented/none/CNNFormer"}:
        raise ValueError(f"Unexpected SSVEP deep decoder panel at {path}")

    def check(values):
        keys = {k for k in values if not ss or "FBCCA" not in k}
        if keys != panel or any(not 0 <= values[k][metric] <= 1 for k in keys):
            raise ValueError(f"Incomplete or nonfinite decoder scores at {path}")

    check(clean)
    check(pres)
    for group, keys in (("inband_8_80" if ss else "conditions", SINGLES),
                        ("composite_inband_8_80" if ss else "composite", COMPOSITE)):
        for key in keys:
            entry = scores[group][key]
            check(entry["noisy"])
            check(entry["denoised"])
    values = []
    for protocol in ("P1", "P2"):
        unit = _extract_unit(task_key, d, protocol)
        if unit is None:
            raise ValueError(f"Missing {protocol} in {path}")
        values.append([unit["gain_mean"], unit["clean_delta"], unit["comp_gain"],
                       *(unit["by_art_gain"][art] for art in ARTIFACTS)])
    return (frozenset(panel), d.get("cv_fold")), np.asarray(values)


def load_task(args, task):
    key = "ssvep_deep" if task == "ssvep" else task
    meta = TASK_META[key]
    matrices = {}
    for label, model, directory in sources(args, task, meta["dir"]):
        files = sorted(directory.glob("*.json"))
        if len(files) != meta["target_units"]:
            raise ValueError(f"{directory}: expected {meta['target_units']} shards, got {len(files)}")
        units = {}
        values = []
        for path in files:
            units[path.stem], unit = read_unit(path, key, model, label in ("A3", "A5", "A6"))
            values.append(unit)
        if label == "R0":
            reference = units
        elif units != reference:
            raise ValueError(f"Unpaired subjects, folds or decoder panels in {directory}")
        matrices[label] = np.stack(values)
    return matrices


def contrasts(task, data):
    """Compute differences at the paired-unit level before inference."""
    for label in data:
        if label != "R0":
            yield "vs R0", "R0", label, data["R0"], data[label]
    if task != "sleep":
        for label in ("A4", "A5"):
            yield "vs R1", "R1", label, data["R1"], data[label]
    if task == "emotion":
        # Hold training recipe fixed through the first two moves, then bridge to v2.1.
        chain = ("R0", "A4", "A5", "R1")
        parts = []
        for a, b in zip(chain, chain[1:]):
            parts.append(data[b] - data[a])
            yield "DEAP decomposition", a, b, data[a], data[b]
        np.testing.assert_allclose(sum(parts), data["R1"] - data["R0"], atol=1e-10)
    if task == "ssvep":
        yield "Gate-0", "R1", "A6", data["R1"], data["A6"]
        yield "channel × spectrum", "A4 − A4b", "R0 − A1", data["A4"] - data["A4b"], data["R0"] - data["A1"]
        yield "channel × normalization", "A4 − A4c", "R0 − A2", data["A4"] - data["A4c"], data["R0"] - data["A2"]


def summarize(args):
    rows = []
    for task in ("ssvep", "mi", "emotion", "sleep"):
        data = load_task(args, task)
        for effect, ref, target, before, after in contrasts(task, data):
            for i, protocol in enumerate(("P1", "P2")):
                for j, metric in enumerate(METRICS):
                    x, y = before[:, i, j], after[:, i, j]
                    rows.append(dict(task=task, protocol=protocol, metric=metric, effect=effect,
                                     reference=ref, target=target, reference_pp=float(x.mean()),
                                     target_pp=float(y.mean()), **paired(y - x)))
    notes = ("R0 is DenoFlow_MC and R1 is DenoFlow_1D. A6 uses the Gate-0 fix256 DenoFlow_1D. "
             "Variants are " + ", ".join(VARIANTS) + ".\n\n"
             "Delta is target minus reference on paired subjects (Sleep uses five C=1 folds). "
             "Gain averages 40 single-artifact conditions. Composite averages four. Clean preservation "
             "measures the change from clean. MI and SSVEP use balanced accuracy. Emotion and Sleep "
             "use macro-F1. SSVEP uses the v2.1 deep panel, with CNNFormer alone for legacy P2.\n\n"
             "DEAP decomposes R1 minus R0 through matched 1D (A4), the changed normalization, "
             "spectral loss and batch size (A5), then the legacy recipe (R1). SSVEP interactions "
             "subtract the 1D effect from the multichannel effect for enabling spectral loss "
             "and for switching from per-channel scaling to trial RMS.")
    report(args.reports, "denoflow_ablation_summary", "DenoFlow controlled ablations", notes, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--fixed-dir", type=Path, help="Gate-0 ssvep_ssvep_bench directory")
    summarize(paths(parser.parse_args()))
