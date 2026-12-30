"""Durable, content-verified array storage for benchmark protocol v4.

The v4 runner treats prepared inputs as immutable facts.  Writers publish an
array only after it is fully flushed and hashed; readers open it read-only and
validate the manifest contract before training starts.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence

import numpy as np


SCHEMA_VERSION = 1
HASH_CHUNK_BYTES = 16 * 1024 * 1024


def canonical_json(payload: Any) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = HASH_CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray, rows_per_chunk: int = 64) -> str:
    """Hash shape, dtype and ordered values without copying a full memmap."""
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(value.dtype.str.encode("ascii"))
    if value.ndim == 0:
        digest.update(np.ascontiguousarray(value).view(np.uint8))
        return digest.hexdigest()
    for start in range(0, len(value), rows_per_chunk):
        chunk = np.ascontiguousarray(value[start:start + rows_per_chunk])
        digest.update(chunk.view(np.uint8))
    return digest.hexdigest()


def atomic_json_dump(payload: Mapping[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.partial-", suffix=".json",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_save_array(array: np.ndarray, path: Path) -> Dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.partial-", suffix=".npy",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, np.asarray(array), allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()
    saved = np.load(path, mmap_mode="r", allow_pickle=False)
    return array_record(path.name, saved)


def array_record(relative_path: str, array: np.ndarray) -> Dict[str, Any]:
    value = np.asarray(array)
    return {
        "path": str(relative_path),
        "shape": list(value.shape),
        "dtype": value.dtype.str,
        "sha256": sha256_array(value),
        "nbytes": int(value.nbytes),
    }


def load_array(
    root: Path, record: Mapping[str, Any], verify_hash: bool = False,
) -> np.ndarray:
    path = Path(root) / str(record["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Prepared array is missing: {path}")
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(value.shape) != list(record["shape"]):
        raise ValueError(f"Prepared array shape mismatch: {path}")
    if value.dtype.str != record["dtype"]:
        raise ValueError(f"Prepared array dtype mismatch: {path}")
    if int(value.nbytes) != int(record["nbytes"]):
        raise ValueError(f"Prepared array size mismatch: {path}")
    if verify_hash and sha256_array(value) != record["sha256"]:
        raise ValueError(f"Prepared array hash mismatch: {path}")
    value.flags.writeable = False
    return value


def joint_contract_hash(
    arrays: Mapping[str, np.ndarray], ordered_names: Sequence[str],
) -> str:
    entries = []
    for name in ordered_names:
        if name not in arrays:
            raise KeyError(f"Missing contract array {name!r}")
        value = np.asarray(arrays[name])
        entries.append({
            "name": name,
            "shape": list(value.shape),
            "dtype": value.dtype.str,
            "sha256": sha256_array(value),
        })
    return sha256_json(entries)


def joint_record_hash(
    records: Mapping[str, Mapping[str, Any]], ordered_names: Sequence[str],
) -> str:
    """Compose already-verified array digests without rereading large files."""
    entries = []
    for name in ordered_names:
        if name not in records:
            raise KeyError(f"Missing contract record {name!r}")
        record = records[name]
        entries.append({
            "name": name,
            "shape": list(record["shape"]),
            "dtype": record["dtype"],
            "sha256": record["sha256"],
        })
    return sha256_json(entries)


def stratified_indices(
    labels: np.ndarray, maximum: Optional[int], seed: int,
) -> np.ndarray:
    """Return the exact deterministic selection used by the v3 cap logic."""
    y = np.asarray(labels)
    if maximum is None or len(y) <= maximum:
        return np.arange(len(y), dtype=np.int64)
    classes, counts = np.unique(y, return_counts=True)
    rng = np.random.RandomState(seed)
    allocations = np.maximum(
        1, np.floor(maximum * counts / counts.sum()).astype(int)
    )
    while allocations.sum() > maximum:
        eligible = np.flatnonzero(allocations > 1)
        allocations[eligible[np.argmax(allocations[eligible])]] -= 1
    while allocations.sum() < maximum:
        eligible = np.flatnonzero(allocations < counts)
        allocations[
            eligible[np.argmax(counts[eligible] - allocations[eligible])]
        ] += 1
    selected = []
    for label, allocation in zip(classes, allocations):
        candidates = np.flatnonzero(y == label)
        selected.extend(rng.choice(candidates, allocation, replace=False))
    return np.sort(np.asarray(selected, dtype=np.int64))


@contextlib.contextmanager
def exclusive_lock(path: Path, wait: bool = False) -> Iterator[None]:
    """Advisory lock that the kernel releases automatically after a crash."""
    from mtb_eeg._runtime import file_lock as fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    operation = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
    try:
        try:
            fcntl.flock(handle.fileno(), operation)
        except BlockingIOError as error:
            raise RuntimeError(f"Prepared cache is already being built: {path}") from error
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"pid": os.getpid()}))
        handle.flush()
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
