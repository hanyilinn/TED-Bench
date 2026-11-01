#!/usr/bin/env python3
"""Print one FACED author MAT schema without interpreting scores."""
from __future__ import annotations

import argparse

import numpy as np
from scipy.io import loadmat


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("path")
    args = p.parse_args()
    data = loadmat(args.path, simplify_cells=True)
    for key, value in data.items():
        if key.startswith("__"):
            continue
        print(key, type(value).__name__, np.shape(value))
        if isinstance(value, dict):
            print("  fields", sorted(value))
        elif isinstance(value, (list, np.ndarray)) and len(value):
            first = value[0]
            print("  first", type(first).__name__, sorted(first) if isinstance(first, dict) else np.shape(first))
            if isinstance(first, dict):
                for field, item in first.items():
                    print("   ", field, type(item).__name__, np.shape(item))


if __name__ == "__main__":
    main()
