"""Master Phase 2 4-GPU Pipeline Runner: executes all 5 benchmark completion batches sequentially across 4 GPUs."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_write_json


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--workers-per-gpu", type=int, default=3)
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--run-dir", type=Path, default=paths().output_root / "phase2")
    args = p.parse_args()

    here = Path(__file__).resolve().parent
    args.run_dir.mkdir(parents=True, exist_ok=True)
    master_status_path = args.run_dir / "master_status.json"

    stages = [
        ("sleep_extended", "run_sleep_extended.py", 4),
        ("mi_extended", "run_mi_extended.py", 4),
        ("ssvep_full", "run_ssvep_full.py", 4),
        ("stress_tests", "run_stress_tests.py", 4),
        ("deap_5model", "run_deap_5model.py", 4),
    ]

    status = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "state": "running",
        "gpus": args.gpus,
        "stages": {},
    }
    atomic_write_json(master_status_path, status)

    for stage_name, script_name, default_wpg in stages:
        wpg = min(args.workers_per_gpu, default_wpg)
        stage_run_dir = args.run_dir / stage_name
        stage_status_file = stage_run_dir / "queue_status.json"
        if stage_status_file.is_file():
            try:
                prev = json.loads(stage_status_file.read_text(encoding="utf-8"))
                if prev.get("state") == "complete" and prev.get("failed", 0) == 0:
                    status["stages"][stage_name] = {"state": "skipped_complete", "completed": prev.get("completed")}
                    atomic_write_json(master_status_path, status)
                    print(f"[MASTER] Skipping completed stage: {stage_name}", flush=True)
                    continue
            except Exception:
                pass

        t0 = time.time()
        status["stages"][stage_name] = {"state": "running", "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        atomic_write_json(master_status_path, status)
        print(f"\n[MASTER] === Starting stage: {stage_name} (gpus={args.gpus}, wpg={wpg}) ===", flush=True)

        cmd = [
            sys.executable,
            "-u",
            str(here / script_name),
            "--gpus",
            args.gpus,
            "--workers-per-gpu",
            str(wpg),
            "--legacy-root",
            str(args.legacy_root),
            "--run-dir",
            str(stage_run_dir),
        ]
        res = subprocess.run(cmd, check=False)
        dur = round(time.time() - t0, 1)
        q_info = {}
        if stage_status_file.is_file():
            try:
                q_info = json.loads(stage_status_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        status["stages"][stage_name] = {
            "state": "complete" if res.returncode == 0 and q_info.get("state") == "complete" else "incomplete",
            "returncode": res.returncode,
            "duration_sec": dur,
            "completed": q_info.get("completed"),
            "total": q_info.get("total_jobs"),
            "failed": q_info.get("failed"),
        }
        atomic_write_json(master_status_path, status)
        print(f"[MASTER] === Finished stage {stage_name}: rc={res.returncode}, dur={dur}s ===", flush=True)
        if res.returncode != 0 or q_info.get("state") != "complete":
            status["state"] = "stopped_on_error"
            atomic_write_json(master_status_path, status)
            raise SystemExit(res.returncode if res.returncode != 0 else 2)

    status["state"] = "complete"
    status["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(master_status_path, status)
    print("[MASTER] ALL PHASE 2 STAGES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
