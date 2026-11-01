#!/usr/bin/env python3
"""Read-only structural audit for the DEAP source workspace."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result = {
        "source": str(args.source.resolve()),
        "read_only_contract": True,
        "labels": {},
        "source_code_sha256": {},
    }
    for name in ("prepare_data_DEAP.py", "cross_validation.py", "networks.py",
                 "baselines.py", "train_model.py", "utils.py"):
        path = args.source / name
        result["source_code_sha256"][name] = sha256(path)

    for endpoint in ("V", "A"):
        root = args.source / f"data_raw_DEAP_{endpoint}"
        files = sorted(root.glob("sub*.hdf"),
                       key=lambda path: int(path.stem.replace("sub", "")))
        subjects = []
        for path in files:
            with h5py.File(path, "r") as handle:
                data = handle["data"]
                labels = np.asarray(handle["label"])
                finite_probe = np.asarray(data[0, 0], dtype=np.float64)
                subjects.append({
                    "subject": int(path.stem.replace("sub", "")),
                    "path": str(path),
                    "file_size": int(path.stat().st_size),
                    "mtime_ns": int(path.stat().st_mtime_ns),
                    "data_shape": list(data.shape),
                    "data_dtype": str(data.dtype),
                    "label_shape": list(labels.shape),
                    "label_dtype": str(labels.dtype),
                    "class_counts_trials": {
                        str(int(value)): int(np.sum(labels[:, 0] == value))
                        for value in np.unique(labels[:, 0])
                    },
                    "finite_probe": bool(np.isfinite(finite_probe).all()),
                })
        result["labels"][endpoint] = {
            "root": str(root),
            "n_subjects": len(files),
            "subjects": subjects,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        endpoint: {
            "n_subjects": entry["n_subjects"],
            "shape": entry["subjects"][0]["data_shape"],
            "counts": [subject["class_counts_trials"]
                       for subject in entry["subjects"]],
        }
        for endpoint, entry in result["labels"].items()
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
