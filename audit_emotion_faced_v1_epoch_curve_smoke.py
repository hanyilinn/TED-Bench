#!/usr/bin/env python3
"""Require exact old/new held-out video prediction parity at the 1x epoch mark."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    new = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    old = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    checks = {
        "same_labels": new["labels"] == old["labels"],
        "same_1x_predictions": new["predictions"]["1"] == old["predictions"],
        "same_1x_macro_f1": new["macro_f1"]["1"] == old["macro_f1"],
        "same_subject_family": new["subject"] == old["subject"]
        and new["family"] == old["family"],
    }
    print(json.dumps(checks, indent=2))
    if not all(checks.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
