#!/usr/bin/env python3
"""Freeze the completed OpenBMI v4 code/result identity before v4.1 work."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    code_contract = root / "queue_v4_openbmi" / "code.sha256"
    if not code_contract.is_file():
        raise FileNotFoundError(code_contract)
    code = []
    for line in code_contract.read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        path = root / relative
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"OpenBMI v4 code drift: {relative}")
        code.append({"path": relative, "sha256": observed})

    result_paths = sorted(
        (root / "results_v4_formal" / "openbmi_mi").glob(
            "formal_v4_openbmi_fold*_standard/protocols_v4_prepared.json"
        )
    )
    if len(result_paths) != 30:
        raise ValueError(f"Expected 30 standard results, found {len(result_paths)}")
    results = []
    for path in result_paths:
        payload = json.loads(path.read_text())
        if payload.get("status") != "complete":
            raise ValueError(f"Incomplete OpenBMI v4 result: {path}")
        results.append({
            "path": str(path.relative_to(root)),
            "sha256": sha256_file(path),
            "identity_sha256": payload["identity_sha256"],
            "fold": int(payload["fold"]),
            "denoisers": payload["denoisers"],
        })

    analysis_files = []
    analysis_root = root / "analysis" / "openbmi_v4_20260821"
    for relative in (
        "OPENBMI_V4_RESULTS_REPORT.md",
        "analysis_summary.json",
        "analyze_openbmi_v4.py",
    ):
        path = analysis_root / relative
        if path.is_file():
            analysis_files.append({
                "path": str(path.relative_to(root)),
                "sha256": sha256_file(path),
            })

    payload = {
        "release": "openbmi_v4_formal_standard_frozen",
        "frozen_at": datetime.now().astimezone().isoformat(),
        "project_root": str(root),
        "code_contract": str(code_contract.relative_to(root)),
        "code": code,
        "results": results,
        "analysis": analysis_files,
        "invariants": {
            "standard_result_count": 30,
            "folds": 5,
            "denoisers": 6,
            "read_only_after_freeze": True,
            "v41_results_must_use_a_separate_root": True,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = args.output_dir / "manifest.json"
    manifest.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    (args.output_dir / "manifest.sha256").write_text(
        f"{sha256_file(manifest)}  manifest.json\n"
    )
    print(f"frozen status=complete manifest={manifest}")


if __name__ == "__main__":
    main()
