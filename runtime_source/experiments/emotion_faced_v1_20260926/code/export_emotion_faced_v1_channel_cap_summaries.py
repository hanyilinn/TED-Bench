#!/usr/bin/env python3
"""Export only FACED channel-cap JSON results, never model weights or source data."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
AMENDMENT = "emotion_faced_v1_channel_cap_dev_20260927"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    subjects = json.loads(args.allocation.read_text(encoding="utf-8"))["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise RuntimeError("unexpected development allocation")
    hashes = {}
    complete = ineligible = 0
    for family in FAMILIES:
        (args.output_root / family).mkdir(parents=True, exist_ok=True)
        for subject in subjects:
            source = args.model_root / family / subject / "summary.json"
            record = json.loads(source.read_text(encoding="utf-8"))
            if (record.get("amendment_id") != AMENDMENT or record.get("family") != family
                    or record.get("subject") != subject
                    or record.get("status") not in {"complete", "ineligible"}):
                raise RuntimeError(f"result identity mismatch: {family}/{subject}")
            complete += record["status"] == "complete"
            ineligible += record["status"] == "ineligible"
            destination = args.output_root / family / f"{subject}.json"
            shutil.copyfile(source, destination)
            hashes[f"{family}/{subject}"] = sha256(destination)
    if complete != 68 or ineligible != 12 or len(hashes) != 80:
        raise RuntimeError("unexpected result coverage")
    manifest = {"amendment_id": AMENDMENT, "n_complete": complete,
                "n_ineligible": ineligible, "summary_sha256": hashes,
                "confirmation_access": False, "reserve_access": False}
    (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"complete": complete, "ineligible": ineligible, "n": len(hashes)}))


if __name__ == "__main__":
    main()
