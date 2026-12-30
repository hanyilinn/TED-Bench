"""Summarize paired reviewer shards using the v2.1 score extractor and equal unit weights."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase9_snr10_v21"))
from aggregate_v21_benchmark import (ARTIFACTS, MODEL_FAMILY, SNR_10, TASK_META,
                                     _extract_unit, _score_entry)

MODELS = [m for m, family in MODEL_FAMILY.items() if family.startswith("1D-")]
TASKS = ("mi", "openbmi", "emotion", "sleep", "ssvep_deep")
FT = "track2_ft_snr10_cleanreg"
ZS = "track1_zs_snr10"
BLIND = "track1b_blind_snr10"
CLASSICAL = "classical_snr10"


def unit_scores(root, tag, model, task, protocols, *, clean_only=False, checkpoint=None,
                calibration=None, policy=None):
    folder = root / tag / TASK_META[task]["dir"] / model
    rows = []
    selected = set()
    for path in sorted(folder.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("status") != "complete":
            continue
        if d["run_tag"] != tag or d["model"] != model or d.get("clean_only", False) != clean_only:
            raise ValueError(f"Unexpected shard identity: {path}")
        if policy and d.get("checkpoint_policy") != policy:
            raise ValueError(f"Wrong checkpoint policy: {path}")
        if checkpoint and d.get("checkpoint_artifact") != checkpoint:
            raise ValueError(f"Wrong checkpoint: {path}")
        if policy == "source_selected":
            selected.add(d.get("checkpoint_artifact"))
        if calibration and d.get("snr_calibration", "nominal256") != calibration:
            raise ValueError(f"Wrong SNR calibration: {path}")
        state = d["paradigms"]["cross_session"] if task in ("mi", "openbmi") else d
        for protocol in protocols:
            if clean_only:
                pres = state["clean_preservation"]
                if task == "ssvep_deep":
                    pres = pres["metrics"]
                delta = (_score_entry(task, protocol, pres)
                         - _score_entry(task, protocol, state["clean"]))
                metrics = {"clean_delta_pp": delta}
            else:
                conds = state["inband_8_80" if task == "ssvep_deep" else "conditions"]
                if len(conds) != len(ARTIFACTS) * len(SNR_10):
                    raise ValueError(f"Incomplete SNR grid: {path}")
                for art in ARTIFACTS:
                    for snr in SNR_10:
                        cell = conds[f"{art}_{snr:.1f}dB"]
                        if any(_score_entry(task, protocol, cell[k]) is None for k in ("denoised", "noisy")):
                            raise ValueError(f"Missing {protocol} scores: {path}")
                u = _extract_unit(task, d, protocol)
                metrics = {"gain_pp": u["gain_mean"], "clean_delta_pp": u["clean_delta"]}
            if not all(np.isfinite(list(metrics.values()))):
                raise ValueError(f"Nonfinite scores: {path}")
            rows.append(dict(unit=path.stem, protocol=protocol, **metrics))
    if len(rows) != TASK_META[task]["target_units"] * len(protocols):
        raise ValueError(f"Incomplete coverage in {folder}: read {len(rows)} unit/protocol pairs")
    if policy == "source_selected" and (len(selected) != 1 or not selected <= set(ARTIFACTS)):
        raise ValueError(f"Inconsistent source-selected checkpoint in {folder}")
    return pd.DataFrame(rows).set_index(["protocol", "unit"]).sort_index(), selected


def matched(frames):
    first = next(iter(frames.values()))
    if any(not v.index.equals(first.index) for v in frames.values()):
        raise ValueError("Unit identifiers differ across reviewer arms")


def sleep_summary(root, out):
    rows = []
    for model in ["BandpassNotch", "WaveletBayes", *MODELS, "DenoFlow_MC"]:
        base = FT if model in MODELS or model == "DenoFlow_MC" else CLASSICAL
        arms = {cal: unit_scores(root, tag, model, "sleep", ["P1", "P2"], calibration=cal)[0]
                for cal, tag in [("nominal256", base), ("decoder100", base + "_sleepcal100")]}
        matched(arms)
        for cal, units in arms.items():
            for protocol, scores in units.groupby(level="protocol"):
                rows.append(dict(model=model, protocol=protocol, calibration=cal,
                                 n_folds=len(scores), **scores.mean().to_dict()))
    tab = pd.DataFrame(rows)
    groups = tab.groupby(["protocol", "calibration"])
    tab["gain_rank"] = groups.gain_pp.rank(ascending=False)
    tab["clean_rank"] = groups.clean_delta_pp.rank(ascending=False)
    tab.sort_values(["protocol", "calibration", "gain_rank", "model"]).to_csv(out / "a2_sleep.csv", index=False)
    tests = []
    for protocol, part in tab.groupby("protocol"):
        for metric in ["gain_rank", "clean_rank"]:
            pair = part.pivot(index="model", columns="calibration", values=metric)
            tau, p = kendalltau(pair.nominal256, pair.decoder100)
            tests.append(dict(protocol=protocol, metric=metric, n_models=len(pair), tau_b=tau, p=p))
    pd.DataFrame(tests).to_csv(out / "a2_rank_agreement.csv", index=False)


def clean_summary(root, out):
    rows = []
    for model in MODELS:
        for task in TASKS:
            frames = {art: unit_scores(root, f"{ZS}_clean_{art}", model, task, ["P1"],
                                       clean_only=True, checkpoint=art, policy="fixed")[0]
                      for art in ARTIFACTS}
            matched(frames)
            delta = {art: x.clean_delta_pp.mean() for art, x in frames.items()}
            rows.append(dict(model=model, dataset=task, n_units=len(frames["EOG"]),
                             **{f"{a}_delta_clean_pp": v for a, v in delta.items()},
                             min_pp=min(delta.values()), mean_pp=np.mean(list(delta.values())),
                             max_pp=max(delta.values()), default_clean_checkpoint="EOG"))
    pd.DataFrame(rows).to_csv(out / "c2_clean_preservation.csv", index=False)


def blind_summary(root, out):
    rows = []
    for model in (m for m in MODELS if m != "EEGDfus"):
        selections = set()
        for task in TASKS:
            aware, _ = unit_scores(root, ZS, model, task, ["P1"])
            blind, chosen = unit_scores(root, BLIND, model, task, ["P1"], policy="source_selected")
            selections.update(chosen)
            matched({"aware": aware, "blind": blind})
            rows.append(dict(model=model, dataset=task, n_units=len(blind), checkpoint=next(iter(chosen)),
                             aware_gain_pp=aware.gain_pp.mean(), blind_gain_pp=blind.gain_pp.mean(),
                             blind_minus_aware_pp=(blind.gain_pp - aware.gain_pp).mean()))
        if len(selections) != 1:
            raise ValueError(f"Blind checkpoint differs across datasets for {model}")
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "c3_paired_gains.csv", index=False)
    means = tab.groupby("dataset")[["aware_gain_pp", "blind_gain_pp", "blind_minus_aware_pp"]].mean()
    means["n_models"] = tab.groupby("dataset").model.count()
    means.to_csv(out / "c3_dataset_means.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--sections", nargs="+", choices=["A2", "C2", "C3"], default=["A2", "C2", "C3"])
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for section in args.sections:
        {"A2": sleep_summary, "C2": clean_summary, "C3": blind_summary}[section](args.run_root, args.out_dir)


if __name__ == "__main__":
    main()
