#!/usr/bin/env python3
"""Persistent, resource-aware scheduler for the AttnSleep residual grid.

It never signals or terminates unrelated processes.  It starts one worker on
each GPU whenever at least MIN_FREE_MB is available, and may add a second worker
after a cooldown when the card still has SECOND_FREE_MB available.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results_sleep_artifact_eval_v1"
OUTPUT = ROOT / "results_sleep_attnsleep_residual_v2"
LOGS = ROOT / "logs_sleep_attnsleep_residual_v2"
STATUS = LOGS / "scheduler_status.json"
FAILURES = LOGS / "failures.jsonl"
RUNNER = ROOT / "run_sleep_attnsleep_residual_grid_v1.py"
POLL_SECONDS = 20
MIN_FREE_MB = 1400
SECOND_FREE_MB = 4200
SECOND_COOLDOWN_SECONDS = 120
MAX_RETRIES = 3
GPUS = (0, 1, 2, 3)

PRIORITY = [
    ("sleepedf78", "subject_wise", "fold_03"),
    ("sleepedf78", "cross_night", "400_N1"),
    ("mass_ss3", "subject_wise", "fold_01"),
    ("sleepedf78", "subject_wise", "fold_05"),
]


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def discover_tasks():
    tasks = []
    for path in SOURCE.glob("*/*/*/manifest.json"):
        try:
            d = load_json(path)
        except Exception:
            continue
        if d.get("status") != "complete" or d.get("phase2_status") != "complete":
            continue
        rel = path.relative_to(SOURCE).parts
        task = (rel[0], rel[1], rel[2])
        if task[0] == "mass_ss3" and task[1] == "cross_night":
            continue
        tasks.append(task)
    rank = {task: i for i, task in enumerate(PRIORITY)}
    return sorted(set(tasks), key=lambda t: (rank.get(t, len(rank)), t))


def is_complete(task) -> bool:
    p = OUTPUT.joinpath(*task, "manifest.json")
    if not p.is_file():
        return False
    try:
        return load_json(p).get("status") == "complete"
    except Exception:
        return False


def gpu_free_mb():
    cmd = ["nvidia-smi", "--query-gpu=index,memory.free",
           "--format=csv,noheader,nounits"]
    text = subprocess.check_output(cmd, text=True)
    result = {}
    for line in text.strip().splitlines():
        idx, free = [int(x.strip()) for x in line.split(",")]
        result[idx] = free
    return result


def write_status(pending, running, retries, free, started_at):
    atomic_json(STATUS, {
        "revision": "sleep_attnsleep_residual_queue_v2",
        "started_at": started_at,
        "updated_at": datetime.now().isoformat(),
        "pending": len(pending),
        "completed": sum(is_complete(t) for t in discover_tasks()),
        "running": [
            {"task": list(v["task"]), "gpu": v["gpu"], "pid": p.pid,
             "attempt": v["attempt"], "log": str(v["log"].relative_to(ROOT))}
            for p, v in running.items()
        ],
        "gpu_free_mb": free,
        "retry_counts": {"/".join(k): v for k, v in retries.items()},
    })


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now().isoformat()
    tasks = discover_tasks()
    if len(tasks) != 191:
        raise RuntimeError(f"expected 191 complete source shards, found {len(tasks)}")
    pending = [t for t in tasks if not is_complete(t)]
    retries = {t: 0 for t in tasks}
    running = {}
    last_launch = {g: 0.0 for g in GPUS}

    while pending or running:
        for proc, meta in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            meta["handle"].close()
            del running[proc]
            task = meta["task"]
            if rc != 0 or not is_complete(task):
                retries[task] += 1
                with open(FAILURES, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "time": datetime.now().isoformat(), "task": task,
                        "gpu": meta["gpu"], "returncode": rc,
                        "attempt": meta["attempt"], "log": str(meta["log"]),
                    }) + "\n")
                if retries[task] < MAX_RETRIES:
                    pending.insert(0, task)

        try:
            free = gpu_free_mb()
        except Exception:
            free = {g: 0 for g in GPUS}
        now = time.time()
        for gpu in GPUS:
            own = [m for m in running.values() if m["gpu"] == gpu]
            if len(own) >= 2 or not pending:
                continue
            threshold = MIN_FREE_MB if not own else SECOND_FREE_MB
            if free.get(gpu, 0) < threshold:
                continue
            if own and now - last_launch[gpu] < SECOND_COOLDOWN_SECONDS:
                continue
            task = pending.pop(0)
            dataset, paradigm, split = task
            attempt = retries[task] + 1
            batch = 8 if free.get(gpu, 0) < 2600 else 16
            log = LOGS / f"gpu{gpu}_{dataset}_{paradigm}_{split}_a{attempt}.log"
            handle = open(log, "a", encoding="utf-8")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env.setdefault("OMP_NUM_THREADS", "2")
            cmd = [
                "python3", str(RUNNER), "--dataset", dataset,
                "--paradigm", paradigm, "--split", split, "--gpu", "0",
                "--denoise-batch-size", str(batch),
            ]
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=handle,
                                    stderr=subprocess.STDOUT,
                                    start_new_session=True)
            running[proc] = {"task": task, "gpu": gpu, "attempt": attempt,
                             "log": log, "handle": handle}
            last_launch[gpu] = now
            free[gpu] = max(0, free[gpu] - threshold)

        write_status(pending, running, retries, free, started_at)
        time.sleep(POLL_SECONDS)

    write_status([], {}, retries, gpu_free_mb(), started_at)
    with open(LOGS / "QUEUE_COMPLETE", "w", encoding="utf-8") as f:
        f.write(datetime.now().isoformat() + "\n")


if __name__ == "__main__":
    main()
