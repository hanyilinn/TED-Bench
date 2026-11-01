#!/usr/bin/env python3
"""Post-confirmation diagnostic of dev-selected denoisers for V/DeepConvNet.

This is retrospective because the rule is being examined after the frozen
confirmation was opened. It cannot revise the v3 confirmation decision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")


def summarize(subject_values: dict[str, float]) -> dict:
    values = np.asarray(list(subject_values.values()), dtype=float)
    return {
        "mean_recovery": float(values.mean()),
        "positive_subjects": int((values > 0).sum()),
        "n_subjects": len(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-summary", type=Path, required=True)
    parser.add_argument("--confirmation-audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dev = json.loads(args.dev_summary.read_text(encoding="utf-8"))
    audit = json.loads(args.confirmation_audit.read_text(encoding="utf-8"))
    dev_family = dev["families"]["V_DC"]
    confirm_family = audit["families"]["V_DC"]
    selected = tuple(
        den for den in DENOISERS
        if dev_family["denoiser_recovery"][den] > 0)
    if not selected:
        raise RuntimeError("development selected no denoisers")
    dev_subjects = dev_family["subject_rows"]
    confirmation_subjects = confirm_family["subject_rows"]

    def combined(stage: str, denoisers: tuple[str, ...]) -> dict:
        if stage == "dev":
            values = {
                sid: float(np.mean([
                    row["denoiser_recovery"][den] for den in denoisers]))
                for sid, row in dev_subjects.items()
            }
        else:
            values = {
                sid: float(np.mean([
                    confirm_family["by_denoiser"][den]["subject_values"][sid]
                    for den in denoisers]))
                for sid in confirmation_subjects
            }
        return {**summarize(values), "subject_values": values}

    result = {
        "status": "post_confirmation_diagnostic_only",
        "family": "V_DC",
        "selection_rule": "Select denoisers with positive mean recovery among the 12 development subjects",
        "selected_denoisers": selected,
        "development": {
            "all_three": combined("dev", DENOISERS),
            "selected": combined("dev", selected),
        },
        "former_confirmation": {
            "all_three": combined("confirm", DENOISERS),
            "selected": combined("confirm", selected),
        },
        "limitation": "Rule was reviewed after the 20-subject v3 result was known; these 20 subjects cannot be counted as an independent confirmation of the revised method.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "denoiser_consistency.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "# V×DeepConvNet denoiser consistency diagnostic", "",
        "Retrospective analysis; the frozen v3 task gate remains failed.",
        f"Development-positive denoisers: {', '.join(selected)}.", "",
        "| Set | Development mean / positive subjects | Former confirmation mean / positive subjects |",
        "|---|---:|---:|",
    ]
    for label, key in (("All three", "all_three"), ("Selected", "selected")):
        d = result["development"][key]
        c = result["former_confirmation"][key]
        lines.append(
            f"| {label} | {d['mean_recovery']:+.4f}; {d['positive_subjects']}/12 | "
            f"{c['mean_recovery']:+.4f}; {c['positive_subjects']}/20 |")
    lines.extend(["", result["limitation"]])
    (args.out / "DENOISER_CONSISTENCY.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
