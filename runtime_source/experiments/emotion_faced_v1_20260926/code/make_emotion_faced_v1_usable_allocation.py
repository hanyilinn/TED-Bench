#!/usr/bin/env python3
"""FACED availability amendment: allocate only NEMAR-converted recordings."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from make_emotion_faced_v1_allocation import keyed_seed, proportional_quotas


SEED = 20260926
FIXED_PILOT_DEVELOPMENT = ("sub-000", "sub-001", "sub-041", "sub-100")
N_DEVELOPMENT = 20
N_CONFIRMATION = 40


def subject_from_path(path: str) -> str:
    match = re.search(r"sub-\d{3}", path)
    if match is None:
        raise RuntimeError(f"path missing subject ID: {path}")
    return match.group(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--participants", type=Path, required=True)
    p.add_argument("--zarr-index", type=Path, required=True)
    p.add_argument("--original-allocation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    participant_bytes = args.participants.read_bytes()
    index_bytes = args.zarr_index.read_bytes()
    original_bytes = args.original_allocation.read_bytes()
    index = json.loads(index_bytes)
    converted = {subject_from_path(store["path"]) for store in index["stores"]}
    failures = {subject_from_path(item["path"]) for item in index["failures"]}
    if len(converted) != 90 or len(failures) != 33 or converted & failures:
        raise RuntimeError("unexpected NEMAR conversion coverage")
    if not set(FIXED_PILOT_DEVELOPMENT) <= converted:
        raise RuntimeError("pilot subject absent from converted recordings")
    with args.participants.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 123:
        raise RuntimeError("participants table count mismatch")
    demographics = {}
    strata = defaultdict(list)
    for row in rows:
        subject = row["participant_id"]
        if subject not in converted:
            continue
        age = int(row["age"])
        sex = row["sex"]
        stratum = f"{sex}|{'age_lt23' if age < 23 else 'age_ge23'}"
        strata[stratum].append(subject)
        demographics[subject] = {"age": age, "sex": sex, "stratum": stratum}
    if len(demographics) != 90:
        raise RuntimeError("converted participant metadata mismatch")
    counts = {name: len(members) for name, members in strata.items()}
    dev_quota = proportional_quotas(counts, N_DEVELOPMENT)
    confirm_quota = proportional_quotas(counts, N_CONFIRMATION)
    fixed_counts = Counter(demographics[s]["stratum"] for s in FIXED_PILOT_DEVELOPMENT)
    development = set(FIXED_PILOT_DEVELOPMENT)
    confirmation = set()
    for stratum in sorted(strata):
        candidates = sorted(set(strata[stratum]) - set(FIXED_PILOT_DEVELOPMENT))
        random.Random(keyed_seed(SEED, "availability_v2", stratum, "development")).shuffle(candidates)
        additional = dev_quota[stratum] - fixed_counts[stratum]
        if additional < 0:
            raise RuntimeError(f"fixed pilot exceeds development quota for {stratum}")
        development.update(candidates[:additional])
        remaining = candidates[additional:]
        random.Random(keyed_seed(SEED, "availability_v2", stratum, "confirmation")).shuffle(remaining)
        confirmation.update(remaining[:confirm_quota[stratum]])
    reserve = converted - development - confirmation
    if (len(development), len(confirmation), len(reserve)) != (20, 40, 30):
        raise RuntimeError("allocation sizes wrong")
    if development & confirmation or development & reserve or confirmation & reserve:
        raise RuntimeError("allocation overlap")
    result = {
        "allocation_id": "emotion_faced_v1_availability_amended_allocation_20260926",
        "supersedes": "emotion_faced_v1_external_allocation_20260926",
        "technical_reason": "NEMAR v1.1.3 conversion index reports 33 corrupt/truncated BDF recordings; original 40-subject confirmation list contained 12 of them. Restrict before any FACED model outcome to the 90 successfully converted recordings.",
        "index_updated_utc": index["updated_utc"],
        "index_source_commit": index["source_commit"],
        "participant_metadata_sha256": hashlib.sha256(participant_bytes).hexdigest(),
        "zarr_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "original_allocation_sha256": hashlib.sha256(original_bytes).hexdigest(),
        "seed": SEED,
        "strata": "sex x age<23 versus age>=23",
        "fixed_pilot_development_subjects": list(FIXED_PILOT_DEVELOPMENT),
        "development_subjects": sorted(development),
        "confirmation_subjects": sorted(confirmation),
        "reserve_subjects": sorted(reserve),
        "technical_unavailable_subjects": sorted(failures),
        "counts_by_stratum": {
            name: {
                "converted_total": counts[name],
                "development": sum(demographics[s]["stratum"] == name for s in development),
                "confirmation": sum(demographics[s]["stratum"] == name for s in confirmation),
                "reserve": sum(demographics[s]["stratum"] == name for s in reserve),
            } for name in sorted(strata)
        },
        "no_trial_ratings_eeg_or_model_outcomes_used": True,
        "confirmation_access_rule": "no confirmation EEG/rating access before method lock"
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"development": len(development), "confirmation": len(confirmation),
                      "reserve": len(reserve), "pilot": list(FIXED_PILOT_DEVELOPMENT),
                      "strata": result["counts_by_stratum"]}, indent=2))


if __name__ == "__main__":
    main()
