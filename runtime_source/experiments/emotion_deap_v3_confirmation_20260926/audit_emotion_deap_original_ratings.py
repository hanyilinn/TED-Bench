#!/usr/bin/env python3
"""Read-only check that DEAP V/A HDF labels match original .dat ratings.

Only the JSON summary is written, outside the read-only source directory.
No original EEG samples or individual ratings are included in the summary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import h5py
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    output = args.out.resolve()
    if output == source or source in output.parents:
        parser.error("The output must be outside the read-only DEAP source tree")

    rows = []
    for subject_index in range(32):
        raw_path = source / "data_preprocessed_python" / f"s{subject_index + 1:02d}.dat"
        with raw_path.open("rb") as handle:
            raw = pickle.load(handle, encoding="latin1")
        ratings = np.asarray(raw["labels"])
        if ratings.shape != (40, 4):
            raise ValueError(f"Unexpected ratings shape: {raw_path}: {ratings.shape}")
        for endpoint, rating_column in (("V", 0), ("A", 1)):
            hdf_path = source / f"data_raw_DEAP_{endpoint}" / f"sub{subject_index}.hdf"
            with h5py.File(hdf_path, "r") as handle:
                hdf_label = np.asarray(handle["label"])
            if hdf_label.shape != (40, 15):
                raise ValueError(f"Unexpected HDF label shape: {hdf_path}: {hdf_label.shape}")
            expected = np.broadcast_to((ratings[:, rating_column] > 5).astype(int)[:, None], (40, 15))
            mismatches = int(np.count_nonzero(hdf_label != expected))
            rows.append({
                "subject_index": subject_index,
                "endpoint": endpoint,
                "ratings_shape": list(ratings.shape),
                "hdf_label_shape": list(hdf_label.shape),
                "compared_segment_labels": int(hdf_label.size),
                "mismatched_segment_labels": mismatches,
                "observed_classes": sorted(int(value) for value in np.unique(hdf_label)),
            })

    result = {
        "source": str(source),
        "read_only_source": True,
        "preparation_script_sha256": sha256(source / "prepare_data_DEAP.py"),
        "n_subjects": 32,
        "n_endpoint_subject_pairs": len(rows),
        "compared_segment_labels": sum(row["compared_segment_labels"] for row in rows),
        "mismatched_segment_labels": sum(row["mismatched_segment_labels"] for row in rows),
        "all_match": all(row["mismatched_segment_labels"] == 0 for row in rows),
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    return 0 if result["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
