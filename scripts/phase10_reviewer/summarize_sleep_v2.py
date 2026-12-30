"""Audit and summarize the 15 non-adjacent MASS-SS3 decoder100_v2 folds."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from stage23_common import BASE, CLASSICAL, COMPOSITE, ROOT, SINGLES, TASK_META, paired
from aggregate_v21_benchmark import MODEL_FAMILY, _extract_unit
from sleep_v2 import ODD_FOLDS, STAGES, stage_f1

ZS = "track1_zs_snr10"
SUFFIX = "_sleepcal100_v2"
TASK = TASK_META["sleep"]["dir"]
NEURAL = tuple(m for m, family in MODEL_FAMILY.items() if family.startswith("1D-") and family != "1D-Flow")
METHODS = {BASE: NEURAL, CLASSICAL: ("BandpassNotch", "WaveletBayes"), ZS: NEURAL}
PROTOCOLS = {"P1": "frozen_clean", "P2": "noise_augmented"}
DECODERS = ("AttnSleep", "DeepSleepNet")


def checked_scores(scores, persons):
    """Return [protocol, fold-or-person, stage] after validating every decoder."""
    keys = [f"{prefix}/none/{d}" for prefix in PROTOCOLS.values() for d in DECODERS]
    if set(scores) != set(keys):
        raise ValueError("Expected both decoders for P1 and P2")
    banks = [scores[k]["cm_by_person"] for k in keys]
    if any(set(bank) != set(persons) for bank in banks):
        raise ValueError("cm_by_person disagrees with test_persons")
    cm = np.asarray([[bank[p] for p in persons] for bank in banks])
    if (cm.shape != (4, 2, 5, 5) or cm.dtype.kind not in "iu"
            or np.any(cm < 0) or not cm.sum(axis=(-1, -2)).all()):
        raise ValueError("Invalid per-person 5x5 integer counts")
    pooled = stage_f1(cm.sum(axis=1))
    stored = np.asarray([scores[k]["macro_f1"] for k in keys])
    if not np.all(np.abs(pooled.mean(axis=1) - stored) < 1e-6):
        raise ValueError("Reconstructed macro_f1 mismatch")
    combined = np.concatenate((pooled[:, None], stage_f1(cm)), axis=1)
    return 100 * combined.reshape(2, 2, 3, 5).mean(axis=1)


def reduce_fold(data, persons):
    def pair(before, after):
        return np.stack([checked_scores(side, persons) for side in (before, after)], axis=1)

    result = {}
    for group, field, grid in (("singles", "conditions", SINGLES), ("composite", "composite", COMPOSITE)):
        entries = data[field]
        if set(entries) != set(grid):
            raise ValueError(f"Incomplete {group} grid")
        result[group] = np.mean([pair(entries[k]["noisy"], entries[k]["denoised"])
                                 for k in grid], axis=0)
    result["clean"] = pair(data["clean"], data["clean_preservation"])
    return result


def hierarchical_ci(values):
    """Balanced two-stage resampling of folds and people within selected folds."""
    rng = np.random.default_rng(42)
    k, size = values.shape
    folds = rng.integers(k, size=(5000, k, 1))
    people = rng.integers(size, size=(5000, k, size))
    return np.percentile(values[folds, people].mean(axis=(1, 2)), [2.5, 97.5])


def icc_fold(values):
    """One-way random-effects ICC(1,1) of individual paired gains."""
    size = values.shape[1]
    between = size * np.var(values.mean(axis=1), ddof=1)
    within = np.var(values, axis=1, ddof=1).mean()
    denom = between + (size - 1) * within
    return (between - within) / denom if denom else None


def statistics(values):
    # [fold, before/after, pooled/person1/person2, stage]
    before, after = values.mean(axis=-1).transpose(1, 0, 2)
    gain = after - before
    low, high = hierarchical_ci(gain[:, 1:])
    f1_low, f1_high = hierarchical_ci(after[:, 1:])
    row = dict(baseline_pct=before[:, 0].mean(), denoised_pct=after[:, 0].mean(),
               **paired(gain[:, 0]), q=None, n_persons=30,
               subject_macro_f1_pct=after[:, 1:].mean(), subject_ci_low_pct=f1_low,
               subject_ci_high_pct=f1_high, subject_gain_pp=gain[:, 1:].mean(),
               subject_ci_low_pp=low, subject_ci_high_pp=high, ICC_fold=icc_fold(gain[:, 1:]))
    for stage, (base, den) in zip(STAGES, values[:, :, 0].mean(axis=0).T):
        row[f"f1_{stage}_pct"] = den
        row[f"gain_{stage}_pp"] = den - base
    return row


def legacy_gains(root, published, tag, model):
    paths = [root / tag / TASK / model / f"fold_{i:02d}.json" for i in range(1, 6)]
    if not all(p.is_file() for p in paths):
        try:
            return {prot: published[tag, model, prot] for prot in PROTOCOLS}
        except KeyError as exc:
            raise ValueError(f"Missing five-fold nominal256 data for {tag}/{model}") from exc
    gains = defaultdict(list)
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["status"] != "complete" or data["fold"] != path.stem or data["model"] != model
                or data["run_tag"] != tag or data.get("snr_calibration", "nominal256") != "nominal256"
                or set(data["conditions"]) != set(SINGLES)):
            raise ValueError(f"Invalid nominal256 shard {path}")
        for prot in PROTOCOLS:
            gains[prot].append(_extract_unit("sleep", data, prot)["gain_mean"])
    return {prot: np.mean(vals) for prot, vals in gains.items()}


def adjust(rows):
    q = 0.
    for i, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        q = max(q, (len(rows) - i) * row["p"])
        row["q"] = min(1., q)
    if rows[0]["condition"] == "singles":
        old = [r["nominal256_gain_pp"] for r in rows]
        new = [r["delta_pp"] for r in rows]
        tau = kendalltau(old, new, variant="b")[0]
        for row in rows:
            row["kendall_tau_b"] = tau if np.isfinite(tau) else None


def write_report(directory, groups, notes):
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / "sleep_v2_k15_summary"
    rows = [row for group in groups.values() for row in group]
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# Sleep staging at 100 Hz", "", notes, "",
             "F1 scores are percentages. Gains and their 95% intervals are in percentage points. "
             "Fold tests use two-sided paired Wilcoxon signed ranks. All bootstrap intervals "
             "use 5,000 draws with seed 42.", ""]

    def table(title, columns, fields):
        lines.extend([f"### {title}", "", "| Method | " + " | ".join(columns) + " |",
                      "|---|" + "---:|" * len(columns)])
        for row in ranked:
            cells = ["—" if row[k] is None else f"{row[k]:.5g}" for k in fields]
            lines.append("| " + row["model"] + " | " + " | ".join(cells) + " |")
        lines.append("")

    for (zs, protocol, condition), group in groups.items():
        ranked = sorted(group, key=lambda r: -r["delta_pp"])
        family = "Track 1" if zs else "Track 2 and classical"
        lines.extend([f"## {family} · {protocol} · {condition}", ""])
        tau = ranked[0]["kendall_tau_b"]
        if tau is not None:
            lines.extend([f"Kendall tau-b against nominal256 (five folds) is {tau:.4f}.", ""])
        table("Fold results", ["Baseline", "Denoised", "Gain", "Lower", "Upper", "p", "Holm q"],
              ["baseline_pct", "denoised_pct", "delta_pp", "ci_low_pp", "ci_high_pp", "p", "q"])
        table("Subject results", ["Macro F1", "Lower", "Upper", "Gain", "Lower", "Upper", "ICC_fold"],
              ["subject_macro_f1_pct", "subject_ci_low_pct", "subject_ci_high_pct", "subject_gain_pp",
               "subject_ci_low_pp", "subject_ci_high_pp", "ICC_fold"])
        table("Stage F1", [*STAGES, "N3 gain"], [*(f"f1_{s}_pct" for s in STAGES), "gain_N3_pp"])
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


def summarize(mtb_root, run_root, wave1_only=False):
    history = mtb_root / "runs/phase9_snr10_v21"
    published = {}
    summary = mtb_root / "leaderboard/v21_snr10_final/v21_summary_all.csv"
    if summary.is_file():
        with summary.open(encoding="utf-8-sig", newline="") as handle:
            published = {(r["track"], r["model"], r["protocol"]): float(r["gain_pp"])
                         for r in csv.DictReader(handle) if r["task"] == "sleep" and r["n_units"] == "5"}

    groups = defaultdict(list)
    cohort = {}
    settings = {}
    included = []
    for tag, models in METHODS.items():
        folder = run_root / (tag + SUFFIX) / TASK
        if tag == ZS:
            if wave1_only:
                continue
            files = (folder / m / (f + ".json") for m in models for f in ODD_FOLDS)
            if not all(p.is_file() and json.loads(p.read_text(encoding="utf-8")).get("status") == "complete"
                       for p in files):
                continue
        included.append(tag)
        for model in models:
            seen = set()
            folds = defaultdict(list)
            model_dir = folder / model
            if {p.stem for p in model_dir.glob("fold_*.json")} != set(ODD_FOLDS):
                raise ValueError(f"Expected exactly the 15 odd folds 01..29 in {model_dir}")
            for fold in ODD_FOLDS:
                path = model_dir / (fold + ".json")
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if (data["status"] != "complete" or data["model"] != model or data["fold"] != fold
                            or data["run_tag"] != tag + SUFFIX or data["snr_calibration"] != "decoder100_v2"):
                        raise ValueError("Wrong shard identity or calibration")
                    inband = data["sleep_train_inband_rms"]
                    if type(inband) is not bool or settings.setdefault(tag, inband) != inband:
                        raise ValueError("Inconsistent sleep_train_inband_rms")
                    ids = data["test_persons"]
                    if len(ids) != 2 or ids != sorted(set(ids)) or seen.intersection(ids):
                        raise ValueError("Expected two disjoint test_persons per fold")
                    seen.update(ids)
                    if cohort.setdefault(fold, ids) != ids:
                        raise ValueError("Unmatched test_persons across methods")
                    for group, values in reduce_fold(data, list(map(str, ids))).items():
                        folds[group].append(values)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}: {exc}") from exc
            if len(seen) != 30:
                raise ValueError("Expected 30 unique MASS subjects")
            old = legacy_gains(history, published, tag, model)
            for group, values in folds.items():
                for i, prot in enumerate(PROTOCOLS):
                    row = dict(track=tag, model=model, protocol=prot, condition=group,
                               sleep_train_inband_rms=inband, **statistics(np.asarray(values)[:, i]),
                               nominal256_gain_pp=old[prot] if group == "singles" else None,
                               kendall_tau_b=None)
                    groups[tag == ZS, prot, group].append(row)

    n_main = len(METHODS[BASE]) + len(METHODS[CLASSICAL])
    n_zs = len(METHODS[ZS])
    for (zs, _, _), rows in groups.items():
        if len(rows) != (n_zs if zs else n_main):
            raise ValueError("Incomplete Holm family")
        adjust(rows)
    notes = (
        "K=15 odd folds (01–29), 30/62 distinct MASS-SS3 subjects. "
        "Track 1 " + ("included. " if ZS in included else "omitted (wave 1 only or incomplete). ") +
        "P1 and P2 equally weight AttnSleep and DeepSleepNet. Each fold pools counts across its two "
        "subjects before computing five-class F1, then averages decoders and conditions. "
        "Primary gains compare denoised with noisy over 40 singles. Composite and clean preservation "
        "are separate comparisons. Stage gains use the same baselines. Holm families are per protocol "
        f"and comparison, with {n_main} Track 2 plus classical methods and a separate {n_zs} for Track 1. "
        "Secondary subject intervals resample folds then people within folds (5,000 draws). "
        "ICC_fold is ICC(1,1) of subject gains. Kendall tau-b compares singles gains against five "
        "nominal256 folds in each family using raw shards or the published v2.1 summary. "
        "A dash indicates an undefined statistic."
    )
    write_report(mtb_root / "leaderboard/phase10_reviewer", groups, notes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtb-root", type=Path, default=ROOT)
    parser.add_argument("--run-root", "--out-dir", type=Path,
                        help="Parent of the v2 run tags (default runs/phase9_snr10_v21)")
    parser.add_argument("--wave1-only", action="store_true", help="Exclude optional Track 1")
    args = parser.parse_args(argv)
    root = args.mtb_root.resolve()
    run_root = args.run_root or root / "runs/phase9_snr10_v21"
    if not args.run_root and not (run_root / (BASE + SUFFIX)).is_dir():
        run_root = root / "runs/phase10_reviewer"
    summarize(root, run_root, args.wave1_only)


if __name__ == "__main__":
    main()
