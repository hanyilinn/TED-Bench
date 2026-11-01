#!/usr/bin/env python3
"""Read-only, pointwise original DEAP .dat-to-HDF waveform provenance audit.

The only output is a JSON summary outside the original source directory.
No EEG arrays, ratings, or participant-level waveforms are exported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import h5py
import numpy as np


ORIGINAL_ORDER = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5", "CP1",
    "P3", "P7", "PO3", "O1", "Oz", "Pz", "Fp2", "AF4", "Fz", "F4",
    "F8", "FC6", "FC2", "Cz", "C4", "T8", "CP6", "CP2", "P4", "P8",
    "PO4", "O2",
]
TS_ORDER = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5", "CP1",
    "P3", "P7", "PO3", "O1", "Fp2", "AF4", "F4", "F8", "FC6", "FC2",
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
]
EXPECTED_SCRIPT_SHA256 = "e848756e6a25b0d2b8ce82be6c3b8f359ae6450164fe8d6f4f6f9a81c6e01e33"
TOLERANCE_UV = 1e-8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subject-count", type=int, choices=(1, 32), required=True)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    output = args.out.resolve()
    if output == source or source in output.parents:
        parser.error("Output must remain outside the read-only DEAP source tree")

    script_hash_before = sha256(source / "prepare_data_DEAP.py")
    if script_hash_before != EXPECTED_SCRIPT_SHA256:
        raise RuntimeError("Original preparation script hash changed; stop before comparison")
    channel_idx = [ORIGINAL_ORDER.index(name) for name in TS_ORDER]
    rows = []
    for subject_index in range(args.subject_count):
        raw_path = source / "data_preprocessed_python" / f"s{subject_index + 1:02d}.dat"
        with raw_path.open("rb") as handle:
            original = pickle.load(handle, encoding="latin1")
        raw_eeg = np.asarray(original["data"])
        if raw_eeg.shape != (40, 40, 8064):
            raise ValueError(f"Unexpected original array: {raw_path}: {raw_eeg.shape}")
        selected = raw_eeg[:, channel_idx, 384:]
        expected = selected.reshape(40, 28, 15, 512).transpose(0, 2, 1, 3)[:, :, None, :, :]
        expected_finite = bool(np.isfinite(expected).all())
        for endpoint in ("V", "A"):
            hdf_path = source / f"data_raw_DEAP_{endpoint}" / f"sub{subject_index}.hdf"
            with h5py.File(hdf_path, "r") as handle:
                dataset = handle["data"]
                hdf_shape = list(dataset.shape)
                hdf_dtype = str(dataset.dtype)
                if hdf_shape != [40, 15, 1, 28, 512]:
                    raise ValueError(f"Unexpected HDF data shape: {hdf_path}: {hdf_shape}")
                observed = dataset[()]
            observed_finite = bool(np.isfinite(observed).all())
            if expected_finite and observed_finite:
                np.subtract(observed, expected, out=observed)
                np.abs(observed, out=observed)
                max_abs_error = float(observed.max())
                mismatched_points = int(np.count_nonzero(observed > TOLERANCE_UV))
            else:
                max_abs_error = None
                mismatched_points = None
            rows.append({
                "subject_index": subject_index,
                "endpoint": endpoint,
                "source_data_shape": list(raw_eeg.shape),
                "hdf_data_shape": hdf_shape,
                "hdf_data_dtype": hdf_dtype,
                "expected_finite": expected_finite,
                "observed_finite": observed_finite,
                "compared_points": int(expected.size),
                "mismatched_points_above_tolerance": mismatched_points,
                "max_abs_error_microvolts": max_abs_error,
            })
        print(f"audited subject {subject_index + 1}/{args.subject_count}", flush=True)

    script_hash_after = sha256(source / "prepare_data_DEAP.py")
    all_pass = (
        len(rows) == args.subject_count * 2
        and script_hash_after == script_hash_before
        and all(row["expected_finite"] and row["observed_finite"] for row in rows)
        and all(row["mismatched_points_above_tolerance"] == 0 for row in rows)
    )
    result = {
        "source": str(source),
        "read_only_source": True,
        "subject_count": args.subject_count,
        "endpoint_subject_pairs": len(rows),
        "tolerance_microvolts": TOLERANCE_UV,
        "script_sha256_before": script_hash_before,
        "script_sha256_after": script_hash_after,
        "total_compared_points": sum(row["compared_points"] for row in rows),
        "total_mismatched_points_above_tolerance": sum(
            row["mismatched_points_above_tolerance"] or 0 for row in rows
        ),
        "all_pass": all_pass,
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
