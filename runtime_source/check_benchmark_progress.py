#!/usr/bin/env python3
"""Summarize benchmark run progress from schema-v2 result JSONs.

Usage:
    python check_benchmark_progress.py [results_dir]

Scans <results_dir>/<task>/<run_id>/protocol_A_*.json and prints, per task and
per classifier, the fold completion, failure count, and the latest fold's
clean/noisy accuracy. Useful for long-running multi-week benchmarks.

Also prints the running worker processes so a stalled fold is easy to spot.
"""
import json
import glob
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def summarize_one(path: Path) -> dict:
    try:
        with open(path) as handle:
            data = json.load(handle)
    except (json.JSONDecodeError, OSError):
        return None
    required = ("task", "classifier", "status", "completed_folds", "expected_folds")
    if data.get("schema_version") != 2 or any(data.get(key) is None for key in required):
        return None
    folds = data.get("folds", {})
    latest = None
    if folds:
        last_name = max(folds)
        fold = folds[last_name]
        latest = {
            "fold": last_name,
            "clean_acc": round(fold.get("clean", {}).get("task_metrics", {}).get("accuracy", float("nan")), 4),
            "n_conditions": len(fold.get("conditions", {})),
            "n_complete": sum(
                1
                for cond in fold.get("conditions", {}).values()
                for md in cond.get("denoisers", {}).values()
                if md.get("status") == "complete"
            ),
            "n_failed": sum(
                1
                for cond in fold.get("conditions", {}).values()
                for md in cond.get("denoisers", {}).values()
                if md.get("status") == "failed"
            ),
            "n_expected": len(fold.get("conditions", {})) * len(data.get("denoisers", [])),
        }
    return {
        "task": data.get("task"),
        "classifier": data.get("classifier"),
        "status": data.get("status"),
        "completed": data.get("completed_folds"),
        "expected": data.get("expected_folds"),
        "failures": len(data.get("failures", [])),
        "latest": latest,
    }


def main() -> int:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    files = sorted(glob.glob(str(base / "*" / "*" / "protocol_A_*.json")))
    if not files:
        print(f"No schema-v2 result JSONs under {base}")
    rows = [summarize_one(Path(f)) for f in files]
    rows = [r for r in rows if r is not None]
    rows.sort(key=lambda r: (r["task"], r["classifier"]))

    print(f"Benchmark results under: {base}")
    print(f"{'task':12s} {'classifier':12s} {'status':12s} {'folds':>10s} {'failures':>8s}  latest")
    print("-" * 80)
    for r in rows:
        latest = r["latest"]
        if latest:
            tail = (
                f"{latest['fold']} clean_acc={latest['clean_acc']:.3f} "
                f"denoise_ok={latest['n_complete']}/{latest['n_expected']}"
            )
            if latest["n_failed"]:
                tail += f" FAILED={latest['n_failed']}"
        else:
            tail = "(no fold persisted yet)"
        print(
            f"{r['task']:12s} {r['classifier']:12s} {str(r['status']):12s} "
            f"{r['completed']}/{r['expected']:<6d} {r['failures']:>8d}  {tail}"
        )

    print("\nRunning benchmark workers:")
    try:
        proc = subprocess.run(
            ["ps", "aux"], capture_output=True, text=True, check=True
        )
        lines = [
            line for line in proc.stdout.splitlines()
            if "run_benchmark_v2.py" in line and "grep" not in line
        ]
        if lines:
            for line in lines:
                parts = line.split(None, 10)
                print(
                    f"  pid={parts[1]} cpu={parts[2]}% mem={int(parts[5]) // 1024}MB "
                    f"{parts[10].strip()[-80:]}"
                )
        else:
            print("  (none running)")
    except FileNotFoundError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
