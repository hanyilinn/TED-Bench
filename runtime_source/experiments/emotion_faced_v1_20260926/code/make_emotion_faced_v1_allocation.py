#!/usr/bin/env python3
"""Demography-stratified FACED development/confirmation allocation.

Only participant metadata are read. No EEG, trial ratings or outcomes are used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


SEED = 20260926
FIXED_DEVELOPMENT = ("sub-000", "sub-001")
N_DEVELOPMENT = 20
N_CONFIRMATION = 40


def keyed_seed(*parts: object) -> int:
    data = "/".join(map(str, parts)).encode("utf-8")
    return int(hashlib.sha256(data).hexdigest()[:16], 16)


def proportional_quotas(counts: dict[str, int], total: int) -> dict[str, int]:
    population = sum(counts.values())
    floors = {name: counts[name] * total // population for name in counts}
    missing = total - sum(floors.values())
    remainders = sorted(
        counts, key=lambda name: (-(counts[name] * total % population), name))
    for name in remainders[:missing]:
        floors[name] += 1
    if sum(floors.values()) != total:
        raise RuntimeError("quota sum mismatch")
    return floors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--participants", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    raw = args.participants.read_bytes()
    with args.participants.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 123:
        raise RuntimeError(f"expected 123 participants, found {len(rows)}")
    ids = [row["participant_id"] for row in rows]
    if len(set(ids)) != len(ids) or set(ids) != {f"sub-{i:03d}" for i in range(123)}:
        raise RuntimeError("unexpected participant IDs")
    strata = defaultdict(list)
    demographics = {}
    for row in rows:
        subject = row["participant_id"]
        age = int(row["age"])
        sex = row["sex"]
        if sex not in {"F", "M"}:
            raise RuntimeError(f"unknown sex value: {sex}")
        stratum = f"{sex}|{'age_lt23' if age < 23 else 'age_ge23'}"
        strata[stratum].append(subject)
        demographics[subject] = {"age": age, "sex": sex, "stratum": stratum}
    counts = {name: len(members) for name, members in strata.items()}
    dev_quotas = proportional_quotas(counts, N_DEVELOPMENT)
    confirm_quotas = proportional_quotas(counts, N_CONFIRMATION)
    development = set(FIXED_DEVELOPMENT)
    confirmation = set()
    fixed_by_stratum = Counter(demographics[s]["stratum"] for s in FIXED_DEVELOPMENT)
    for stratum in sorted(strata):
        candidates = sorted(set(strata[stratum]) - set(FIXED_DEVELOPMENT))
        random.Random(keyed_seed(SEED, stratum, "development")).shuffle(candidates)
        additional = dev_quotas[stratum] - fixed_by_stratum[stratum]
        if additional < 0:
            raise RuntimeError("fixed development exceeds stratum quota")
        development.update(candidates[:additional])
        remaining = candidates[additional:]
        random.Random(keyed_seed(SEED, stratum, "confirmation")).shuffle(remaining)
        confirmation.update(remaining[:confirm_quotas[stratum]])
    reserve = set(ids) - development - confirmation
    if len(development) != N_DEVELOPMENT or len(confirmation) != N_CONFIRMATION:
        raise RuntimeError("allocation size mismatch")
    if development & confirmation or development & reserve or confirmation & reserve:
        raise RuntimeError("overlapping allocation")
    # Pilot includes the already-inspected metadata subjects and two
    # demographically contrasting development subjects, chosen without labels.
    pilot = list(FIXED_DEVELOPMENT)
    for desired in ("M|age_lt23", "F|age_ge23"):
        choices = sorted(s for s in development - set(pilot)
                         if demographics[s]["stratum"] == desired)
        if choices:
            pilot.append(choices[0])
    for subject in sorted(development):
        if len(pilot) >= 4:
            break
        if subject not in pilot:
            pilot.append(subject)
    out = {
        "allocation_id": "emotion_faced_v1_external_allocation_20260926",
        "dataset": "NEMAR nm000112 v1.1.3",
        "participant_metadata_sha256": hashlib.sha256(raw).hexdigest(),
        "seed": SEED, "strata": "sex x age<23 versus age>=23",
        "preassigned_development_metadata_inspected": list(FIXED_DEVELOPMENT),
        "development_subjects": sorted(development),
        "confirmation_subjects": sorted(confirmation),
        "reserve_subjects": sorted(reserve),
        "pilot_development_subjects": pilot,
        "counts_by_stratum": {
            stratum: {
                "total": counts[stratum],
                "development": sum(demographics[s]["stratum"] == stratum for s in development),
                "confirmation": sum(demographics[s]["stratum"] == stratum for s in confirmation),
                "reserve": sum(demographics[s]["stratum"] == stratum for s in reserve),
            }
            for stratum in sorted(strata)
        },
        "no_ratings_or_eeg_used_for_allocation": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"development": len(development),
                      "confirmation": len(confirmation), "reserve": len(reserve),
                      "pilot": pilot, "strata": out["counts_by_stratum"]},
                     indent=2))


if __name__ == "__main__":
    main()
