#!/usr/bin/env python3
"""Deprecated entry point for the invalid legacy 250 Hz protocol."""
import sys


def main() -> int:
    print(
        "ERROR: run_benchmark.py is disabled because its legacy protocol "
        "splits 4-second MI trials and does not enforce artifact holdout. "
        "Use: python -u run_benchmark_v2.py --help",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
