"""Audit the 630 full-panel SSVEP shards before publishing paired results."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json

import numpy as np

from eval_ssvep_p2_snr10 import (DEFAULT_MODELS, HISTORICAL, METRICS, MODELS, SUBJECTS, score_panels,
                                  shard_path, validate)
from stage23_common import ARTIFACTS, COMPOSITE, SINGLES, add_paths, paired, paths, report

PANELS = {"P1": "p1", "Primary P2": "p2_primary", "C1 legacy_broadband": "p2_c1",
          "C2 inband_snr10": "p2_c2", "Legacy P2": "legacy_p2"}


def assert_decoder_sets(p1_decoders, p2_decoders):
    if not set(p1_decoders) == set(p2_decoders) == {"CNNFormer", "SSVEPformer"}:
        raise AssertionError(f"Unmatched P1/P2 decoders: {p1_decoders}, {p2_decoders}")


def check_parity(data, old):
    if (old["status"] != "complete" or old["subject"] != data["subject"]
            or old["model"] != data["model"]):
        raise ValueError("Historical shard mismatch")
    historical = dict(score_panels(old))
    for label, new in score_panels(data):
        ref = historical[label]
        for name, original in HISTORICAL.items():
            for metric in METRICS:
                if not abs(new[name][metric] - ref[original][metric]) < 1e-6:
                    raise ValueError(f"Parity failed at {label}/{name}/{metric}")


def reduce_unit(data):
    scores = dict(score_panels(data))
    families = {prefix: {k[len(prefix) + 1:] for k in data["clean"] if k.startswith(prefix + "_")}
                for prefix in PANELS.values()}
    for prefix in ("p2_primary", "p2_c2"):
        assert_decoder_sets(families["p1"], families[prefix])
    for arm, prefix in PANELS.items():
        keys = [f"{prefix}_{d}" for d in sorted(families[prefix])]
        values = {key: 100 * np.mean([s[d]["balanced_accuracy"] for d in keys])
                  for key, s in scores.items()}
        yield arm, "clean preservation", (values["clean"], values["clean_preservation"])
        groups = {"all singles": SINGLES, "composite": COMPOSITE,
                  **{a: [k for k in SINGLES if k.startswith(a + "_")] for a in ARTIFACTS}}
        for group, indices in groups.items():
            yield arm, group, tuple(np.mean([values[f"{i}/{side}"] for i in indices])
                                    for side in ("noisy", "denoised"))


def holm(rows):
    # Preserve the original 18-method family when the reproduction panel is included.
    names = {row["model"] for row in rows}
    if len(names) != len(rows) or names not in (set(DEFAULT_MODELS), set(MODELS)):
        raise ValueError("Holm correction requires a complete method panel")
    for group in (set(DEFAULT_MODELS), names.difference(DEFAULT_MODELS)):
        family = [row for row in rows if row["model"] in group]
        q = 0.
        for i, row in enumerate(sorted(family, key=lambda r: r["p"])):
            q = max(q, (len(family) - i) * row["p"])
            row["q"] = min(1., q)


def summarize(args):
    groups = defaultdict(list)
    checked = 0
    for model in DEFAULT_MODELS:
        units = defaultdict(list)
        for subject in SUBJECTS:
            path = shard_path(args.out_dir, model, subject)
            old = shard_path(args.history, model, subject, historical=True)
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                json.dumps(data, allow_nan=False)
                validate(data, model, subject)
                if old.is_file():
                    check_parity(data, json.loads(old.read_text(encoding="utf-8")))
                    checked += 1
                for arm, group, pair in reduce_unit(data):
                    units[arm, group].append(pair)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
        for (arm, group), pairs in units.items():
            before, after = np.asarray(pairs).T
            groups[arm, group].append(dict(arm=arm, condition=group, model=model,
                                           baseline_pct=float(before.mean()), denoised_pct=float(after.mean()),
                                           **paired(after - before)))
    for rows in groups.values():
        holm(rows)
    notes = (f"Validated 630 shards (35 subjects × 18 methods). Historical parity passed for "
             f"{checked}/630 available comparisons. P1, Primary P2 and C2 average CNNFormer "
             "and SSVEPformer balanced accuracy equally. C1 reports SSVEPformer alone. "
             "Legacy P2 reports CNNFormer alone. Each subject contributes one mean per condition. "
             "Delta compares denoised with noisy, or preserved with clean for clean preservation. "
             "Holm q controls 18 methods within each arm and condition.")
    report(args.reports, "ssvep_p2_full_summary", "SSVEP protocol comparison", notes,
           [row for rows in groups.values() for row in rows])
    print(notes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    summarize(paths(parser.parse_args()))
