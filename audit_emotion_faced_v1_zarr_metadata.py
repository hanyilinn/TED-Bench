#!/usr/bin/env python3
"""Metadata-only technical audit of all NEMAR-converted FACED stores."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import aiohttp


BASE = "https://nemar.s3.us-east-2.amazonaws.com/nm000112/zarr/"
CANONICAL = (
    "Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2", "FC5",
    "FC6", "Cz", "C3", "C4", "T7", "T8", "CP1", "CP2", "CP5", "CP6",
    "Pz", "P3", "P4", "P7", "P8", "PO3", "PO4", "Oz", "O1", "O2",
)
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
EXCLUDED = {"A1", "A2", "HEOR", "HEOL"}


async def get_json(session: aiohttp.ClientSession, semaphore: asyncio.Semaphore,
                   url: str):
    async with semaphore:
        for attempt in range(3):
            try:
                async with session.get(url) as response:
                    response.raise_for_status()
                    return await response.json()
            except (aiohttp.ClientError, asyncio.TimeoutError):
                if attempt == 2:
                    raise
                await asyncio.sleep(attempt + 1)
    raise RuntimeError("unreachable")


async def inspect_one(session, semaphore, store):
    sid = store["path"].split("/")[0]
    groups = [g for g in store["groups"]
              if g["modality"] == "EEG" and float(g["rate"]) == 250.0]
    if len(groups) != 1:
        return sid, {"usable": False, "reason": "not_exactly_one_250hz_eeg_group"}
    prefix = BASE + store["zarr"] + "/" + groups[0]["name"]
    try:
        group_json, array_json = await asyncio.gather(
            get_json(session, semaphore, prefix + "/zarr.json"),
            get_json(session, semaphore, prefix + "/0/zarr.json"))
    except Exception as exc:
        return sid, {"usable": False, "reason": f"metadata_fetch_error:{exc}"}
    group_attrs = group_json["attributes"]
    array_attrs = array_json["attributes"]
    names = [row["label"] for row in group_attrs["channels"]]
    scalp = [ALIASES.get(name, name) for name in names if name not in EXCLUDED]
    source_rate = float(array_attrs["source_rate_hz"])
    anti_alias = bool(array_attrs["anti_aliased"])
    inference = bool(array_attrs["usable_for_inference"])
    units_ok = all(row["unit"] == "µV" for row in group_attrs["channels"])
    conditions = {
        "array_32_channels": int(array_json["shape"][0]) == 32,
        "group_rate_250": float(group_attrs["rate"]) == 250.0,
        "canonical_30_scalp_positions": tuple(scalp) == CANONICAL,
        "microvolt_units": units_ok,
        "usable_for_inference": inference,
        "antialias_or_native_250": source_rate == 250.0 or anti_alias,
    }
    return sid, {
        "usable": all(conditions.values()),
        "conditions": conditions,
        "source_rate_hz": source_rate,
        "anti_aliased": anti_alias,
        "source_channel_labels": names,
        "canonical_scalp_labels": scalp,
        "array_shape": array_json["shape"],
        "group": groups[0]["name"],
    }


async def audit(index):
    semaphore = asyncio.Semaphore(12)
    timeout = aiohttp.ClientTimeout(total=90)
    connector = aiohttp.TCPConnector(limit=16)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        rows = await asyncio.gather(*(inspect_one(session, semaphore, item)
                                      for item in index["stores"]))
    return {sid: row for sid, row in rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    index = json.loads(args.index.read_text(encoding="utf-8"))
    rows = asyncio.run(audit(index))
    if len(rows) != 90:
        raise RuntimeError("metadata audit did not cover all 90 stores")
    passed = sorted(sid for sid, row in rows.items() if row["usable"])
    failed = {sid: row for sid, row in rows.items() if not row["usable"]}
    result = {"audit_id": "emotion_faced_v1_zarr_metadata_20260926",
              "scope": "archive technical metadata only, no ratings or EEG samples",
              "n_converted": 90, "n_technically_usable": len(passed),
              "usable_subjects": passed, "failed_subjects": failed,
              "subject_rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"n_usable": len(passed), "n_failed": len(failed),
                      "failed_ids": sorted(failed),
                      "pilot": {sid: rows[sid]["usable"]
                                for sid in ("sub-000", "sub-001", "sub-041", "sub-100")}},
                     indent=2))


if __name__ == "__main__":
    main()
