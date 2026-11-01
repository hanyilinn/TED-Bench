#!/usr/bin/env python3
"""Read a small pilot FACED Zarr slice without accessing held-out subjects."""
from __future__ import annotations

import time

import numpy as np
import zarr
from zarr.storage import FsspecStore


def main():
    uri = ("s3://nemar/nm000112/zarr/sub-000/eeg/"
           "sub-000_task-watchingVideoClips_eeg.zarr")
    start = time.monotonic()
    store = FsspecStore.from_url(
        uri, storage_options={"anon": True,
                              "client_kwargs": {"region_name": "us-east-2"}})
    root = zarr.open_group(store=store, mode="r", zarr_format=3)
    array = root["eeg_250hz"]["0"]
    sample = np.asarray(array[0:2, 122500:123000])
    scale = np.asarray(array.attrs["scale"][:2], dtype=np.float64)
    offset = np.asarray(array.attrs["offset"][:2], dtype=np.float64)
    physical = sample.astype(np.float64) * scale[:, None] + offset[:, None]
    print({"shape": array.shape, "sample_shape": sample.shape,
           "dtype": str(sample.dtype), "physical_unit": "microvolt",
           "sample_min_uv": float(physical.min()),
           "sample_max_uv": float(physical.max()),
           "elapsed_seconds": round(time.monotonic() - start, 3)})


if __name__ == "__main__":
    main()
