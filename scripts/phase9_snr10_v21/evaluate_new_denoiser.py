"""Compatibility launcher for the packaged v3 evaluator. See ted-bench evaluate --help."""
import sys
from mtb_eeg.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["evaluate", *sys.argv[1:]]))
