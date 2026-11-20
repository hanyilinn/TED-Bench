"""Shared multi-GPU resumable queue runner and atomic JSON utilities for Phase 2."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


def atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def is_shard_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("status") == "complete"
    except Exception:
        return False


def run_gpu_pool(
    jobs: Sequence[Tuple[str, Path, List[str]]],
    gpus: Sequence[str],
    workers_per_gpu: int,
    run_dir: Path,
    max_failures: int = 8,
    poll_sec: float = 1.5,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    """Dispatch resumable worker commands across multiple GPUs with bounded concurrency.

    Each item in ``jobs`` is ``(job_id, output_json_path, cmd_args_without_gpu)``.
    The runner appends ``--gpu <gpu_id>`` to each command.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "queue_status.json"
    stop_flag = run_dir / "STOP_AFTER_CURRENT"

    pending = deque()
    skipped = []
    for job_id, out_json, cmd in jobs:
        if is_shard_complete(out_json):
            skipped.append(job_id)
        else:
            pending.append((job_id, out_json, cmd))

    total = len(jobs)
    completed = list(skipped)
    failed: List[Dict[str, object]] = []
    # active: slot_key -> (gpu_id, job_id, out_json, proc, log_handle, start_time)
    active: Dict[Tuple[str, int], Tuple[str, str, Path, subprocess.Popen, object, float]] = {}
    slots = [(str(g), w) for g in gpus for w in range(int(workers_per_gpu))]

    base_env = os.environ.copy()
    base_env.setdefault("OMP_NUM_THREADS", "2")
    base_env.setdefault("MKL_NUM_THREADS", "2")
    base_env.setdefault("OPENBLAS_NUM_THREADS", "2")
    base_env.setdefault("NUMEXPR_NUM_THREADS", "2")
    base_env.setdefault("PYTHONUNBUFFERED", "1")
    if extra_env:
        base_env.update(extra_env)

    t_start = time.time()

    def _save_status(state: str = "running") -> None:
        elapsed = time.time() - t_start
        done_new = len(completed) - len(skipped)
        rate = done_new / max(elapsed, 1e-6)
        eta_min = (len(pending) + len(active)) / rate / 60.0 if rate > 0 else None
        payload = {
            "state": state,
            "total_jobs": total,
            "completed": len(completed),
            "skipped_existing": len(skipped),
            "running": len(active),
            "pending": len(pending),
            "failed": len(failed),
            "elapsed_sec": round(elapsed, 1),
            "eta_min": None if eta_min is None else round(eta_min, 1),
            "active_jobs": {f"gpu{g}_w{w}": info[1] for (g, w), info in active.items()},
            "failures": failed[-20:],
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        atomic_write_json(status_path, payload)

    _save_status("starting")
    print(
        f"[POOL] total={total}, skipped={len(skipped)}, pending={len(pending)}, "
        f"gpus={list(gpus)}, slots={len(slots)}",
        flush=True,
    )

    while pending or active:
        # 1. Reap finished workers
        for slot_key in list(active.keys()):
            gpu_id, job_id, out_json, proc, log_fh, t0 = active[slot_key]
            rc = proc.poll()
            if rc is None:
                continue
            log_fh.close()
            dur = time.time() - t0
            del active[slot_key]
            if rc == 0 and is_shard_complete(out_json):
                completed.append(job_id)
                print(
                    f"[DONE] ({len(completed)}/{total}) {job_id} on gpu{gpu_id} in {dur:.1f}s",
                    flush=True,
                )
            else:
                failed.append({"job_id": job_id, "gpu": gpu_id, "returncode": rc, "duration_sec": round(dur, 1)})
                print(
                    f"[FAIL] {job_id} on gpu{gpu_id} rc={rc} in {dur:.1f}s (total fails={len(failed)})",
                    flush=True,
                )

        # 2. Launch new workers into free slots unless stopping or failure cap hit
        if not stop_flag.exists() and len(failed) < max_failures:
            for slot_key in slots:
                if slot_key in active or not pending:
                    continue
                gpu_id, _ = slot_key
                job_id, out_json, cmd = pending.popleft()
                safe_name = job_id.replace("/", "__")
                log_file = logs_dir / f"{safe_name}.log"
                log_fh = log_file.open("w", encoding="utf-8")
                full_cmd = list(cmd) + ["--gpu", str(gpu_id)]
                proc = subprocess.Popen(
                    full_cmd,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    env=base_env,
                )
                active[slot_key] = (gpu_id, job_id, out_json, proc, log_fh, time.time())
                print(f"[LAUNCH] {job_id} -> gpu{gpu_id} (pid={proc.pid})", flush=True)
        elif stop_flag.exists() or len(failed) >= max_failures:
            pending.clear()

        _save_status("running" if active else "finished")
        if active:
            time.sleep(poll_sec)

    final_state = "complete" if (len(completed) == total and len(failed) == 0) else "incomplete"
    _save_status(final_state)
    print(f"[POOL FINISHED] state={final_state} completed={len(completed)}/{total} failed={len(failed)}", flush=True)
    return json.loads(status_path.read_text(encoding="utf-8"))
