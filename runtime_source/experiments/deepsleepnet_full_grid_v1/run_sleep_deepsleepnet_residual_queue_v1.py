#!/usr/bin/env python3
"""Persistent GPU scheduler for the full DeepSleepNet sleep-denoising grid.

The queue discovers the 191 completed source shards, skips verified completed
outputs, never signals unrelated jobs, and opportunistically runs up to two
workers per visible GPU when memory permits.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

EXP = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "results_sleep_artifact_eval_v1"
OUTPUT = EXP / "outputs"
LOGS = EXP / "logs"
STATUS = LOGS / "scheduler_status.json"
FAILURES = LOGS / "failures.jsonl"
RUNNER = EXP / "run_sleep_deepsleepnet_residual_grid_v1.py"
POLL_SECONDS = 20
MIN_FREE_MB = 1700
SECOND_FREE_MB = 4400
SECOND_COOLDOWN_SECONDS = 60
MAX_WORKERS_PER_GPU = 2
MAX_RETRIES = 3
GPUS = (0, 1, 2, 3)

PRIORITY = [
    ("sleepedf78", "subject_wise", "fold_03"),
    ("mass_ss3", "subject_wise", "fold_01"),
    ("sleepedf78", "subject_wise", "fold_05"),
    ("sleepedf78", "cross_night", "400_N1"),
]


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def discover_tasks():
    tasks = []
    for path in SOURCE.glob("*/*/*/manifest.json"):
        try:
            data = load_json(path)
        except Exception:
            continue
        if data.get("status") != "complete" or data.get("phase2_status") != "complete":
            continue
        rel = path.relative_to(SOURCE).parts
        task = (rel[0], rel[1], rel[2])
        if task[0] == "mass_ss3" and task[1] == "cross_night":
            continue
        tasks.append(task)
    priority = {task: i for i, task in enumerate(PRIORITY)}
    return sorted(set(tasks), key=lambda task: (
        priority.get(task, len(priority)),
        0 if task[1] == "subject_wise" else 1,
        task,
    ))


def is_complete(task) -> bool:
    path = OUTPUT.joinpath(*task, "manifest.json")
    if not path.is_file():
        return False
    try:
        manifest = load_json(path)
        return (manifest.get("status") == "complete" and
                manifest.get("identity", {}).get("alpha") == 0.2 and
                manifest.get("identity", {}).get("metric_label_space") == [0, 1, 2, 3, 4])
    except Exception:
        return False


def gpu_free_mb():
    command = ["nvidia-smi", "--query-gpu=index,memory.free",
               "--format=csv,noheader,nounits"]
    text = subprocess.check_output(command, text=True)
    result = {}
    for line in text.strip().splitlines():
        index, free = [int(value.strip()) for value in line.split(",")]
        result[index] = free
    return result


def write_status(pending, running, retries, free, started_at):
    tasks = discover_tasks()
    atomic_json(STATUS, {
        "revision": "sleep_deepsleepnet_residual_queue_v1",
        "started_at": started_at,
        "updated_at": datetime.now().isoformat(),
        "total": len(tasks),
        "pending": len(pending),
        "completed": sum(is_complete(task) for task in tasks),
        "running": [
            {"task": list(meta["task"]), "gpu": meta["gpu"], "pid": process.pid,
             "attempt": meta["attempt"], "log": str(meta["log"].relative_to(PROJECT))}
            for process, meta in running.items()
        ],
        "gpu_free_mb": free,
        "retry_counts": {"/".join(task): value for task, value in retries.items() if value},
    })


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now().isoformat()
    tasks = discover_tasks()
    if len(tasks) != 191:
        raise RuntimeError(f"expected 191 complete source shards, found {len(tasks)}")
    pending = [task for task in tasks if not is_complete(task)]
    retries = {task: 0 for task in tasks}
    running = {}
    last_launch = {gpu: 0.0 for gpu in GPUS}

    while pending or running:
        for process, meta in list(running.items()):
            returncode = process.poll()
            if returncode is None:
                continue
            meta["handle"].close()
            del running[process]
            task = meta["task"]
            if returncode != 0 or not is_complete(task):
                retries[task] += 1
                with open(FAILURES, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "time": datetime.now().isoformat(), "task": task,
                        "gpu": meta["gpu"], "returncode": returncode,
                        "attempt": meta["attempt"], "log": str(meta["log"]),
                    }) + "\n")
                if retries[task] < MAX_RETRIES:
                    pending.insert(0, task)

        try:
            free = gpu_free_mb()
        except Exception:
            free = {gpu: 0 for gpu in GPUS}
        now = time.time()
        for gpu in GPUS:
            own = [meta for meta in running.values() if meta["gpu"] == gpu]
            if len(own) >= MAX_WORKERS_PER_GPU or not pending:
                continue
            threshold = MIN_FREE_MB if not own else SECOND_FREE_MB
            if free.get(gpu, 0) < threshold:
                continue
            if own and now - last_launch[gpu] < SECOND_COOLDOWN_SECONDS:
                continue
            task = pending.pop(0)
            dataset, paradigm, split = task
            attempt = retries[task] + 1
            batch = 8 if free.get(gpu, 0) < 3200 else 16
            log = LOGS / f"gpu{gpu}_{dataset}_{paradigm}_{split}_a{attempt}.log"
            handle = open(log, "a", encoding="utf-8")
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            environment.setdefault("OMP_NUM_THREADS", "2")
            environment.setdefault("MKL_NUM_THREADS", "2")
            command = [
                "python3", str(RUNNER), "--dataset", dataset,
                "--paradigm", paradigm, "--split", split, "--gpu", "0",
                "--alpha", "0.2", "--denoise-batch-size", str(batch),
            ]
            process = subprocess.Popen(
                command, cwd=PROJECT, env=environment, stdout=handle,
                stderr=subprocess.STDOUT, start_new_session=True)
            running[process] = {"task": task, "gpu": gpu, "attempt": attempt,
                                "log": log, "handle": handle}
            last_launch[gpu] = now
            free[gpu] = max(0, free[gpu] - threshold)

        write_status(pending, running, retries, free, started_at)
        time.sleep(POLL_SECONDS)

    write_status([], {}, retries, gpu_free_mb(), started_at)
    (LOGS / "QUEUE_COMPLETE").write_text(datetime.now().isoformat() + "\n")


if __name__ == "__main__":
    main()
