#!/usr/bin/env python3
"""Safely reclaim a generated denoiser cache after its result shard completes."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from run_benchmark_v2 import DEFAULT_DENOISERS
from utils.prepared_cache_v4 import atomic_json_dump


def _read(path: Path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--denoiser", choices=DEFAULT_DENOISERS, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()

    model_dir = (
        args.cache_dir / "folds" / f"fold_{args.fold}" / "denoisers"
        / args.denoiser
    ).resolve()
    expected_parent = (
        args.cache_dir / "folds" / f"fold_{args.fold}" / "denoisers"
    ).resolve()
    if model_dir.parent != expected_parent or not model_dir.is_dir():
        raise ValueError(f"Refusing unexpected reclaim target: {model_dir}")
    manifest = _read(model_dir / "manifest.json")
    result = _read(args.result)
    if result.get("status") != "complete":
        raise RuntimeError("Result shard is not complete; cache will be retained")
    if result.get("fold") != args.fold or result.get("denoisers") != [args.denoiser]:
        raise ValueError("Result shard does not identify the requested fold/model")
    if (
        result.get("denoiser_dependencies", {}).get(args.denoiser)
        != manifest.get("dependency_sha256")
        or result.get("denoiser_contents", {}).get(args.denoiser)
        != manifest.get("content_sha256")
    ):
        raise ValueError("Result and denoiser cache identities do not match")

    reclaim_root = expected_parent / "reclaimed"
    reclaim_root.mkdir(parents=True, exist_ok=True)
    temporary = expected_parent / f".reclaiming-{args.denoiser}-{uuid.uuid4().hex}"
    os.replace(model_dir, temporary)
    reclaimed_bytes = sum(
        path.stat().st_size for path in temporary.rglob("*") if path.is_file()
    )
    shutil.rmtree(temporary)
    atomic_json_dump({
        "status": "reclaimed",
        "fold": args.fold,
        "denoiser": args.denoiser,
        "dependency_sha256": manifest["dependency_sha256"],
        "content_sha256": manifest["content_sha256"],
        "result": str(args.result.resolve()),
        "reclaimed_bytes": int(reclaimed_bytes),
        "reclaimed_at": datetime.now().isoformat(),
    }, reclaim_root / f"{args.denoiser}.json")
    print(f"reclaimed denoiser={args.denoiser} bytes={reclaimed_bytes}")


if __name__ == "__main__":
    main()
