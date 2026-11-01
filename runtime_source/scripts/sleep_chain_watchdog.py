#!/usr/bin/env python3
"""Keep the sleep-branch GPU chain running until all of its work is done.

Motivated by 2026-09-11: the host rebooted at 17:22-17:24 and silently killed a
multi-day chain -- the three runners, the queue script and the launcher all died
together, three state files were left stuck at ``status=starting``, and nothing
brought them back.  Neither ``setsid`` nor ``nohup`` survives a reboot, so
survival needs an external trigger: this script, run from cron on ``@reboot``
and periodically.

It is written to be safe to run at any time:

  * it relaunches ONLY when work demonstrably remains AND nothing is running, so
    it can never double-start the chain;
  * "running" covers both the chain driver and any stray runner, so a lingering
    runner cannot be joined by a second chain;
  * concurrent watchdogs are serialised by an flock, so a periodic run and a
    ``@reboot`` run cannot race;
  * the remaining work is read from the result manifests, not from a sentinel
    file, so it stays correct even if the chain is edited or restarted by hand.

Exit codes: 0 = nothing to do (or relaunched), 1 = relaunch failed.
"""

from __future__ import annotations

import fcntl
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path("/data2/ylhan2026/09_Benchmark_EEGDenoise")
RESULTS = ROOT / "results_sleep_artifact_eval_v1"
QUEUE = ROOT / "queue_sleep_chain"
LOG = QUEUE / "watchdog.log"
LOCK = QUEUE / "watchdog.lock"
CHAIN = ROOT / "scripts" / "launch_sleep_chain_detached.sh"

# (label, directory of the manifests, does this stage use Phase-2 semantics?)
#
# cross_night was False (Phase-1 semantics) until 2026-09-14, when its frozen
# grid finished and a cross_night Phase-2 stage was added to the chain.  Leaving
# it False would have read `status == complete` -- which Phase 1 sets and Phase 2
# never clears -- and reported a regime with 150 un-trained shards as finished,
# so the watchdog would never have restarted it.  It is a Phase-2 stage now.
STAGES = (
    ("edf_sw", RESULTS / "sleepedf78" / "subject_wise", True),
    ("cross_night", RESULTS / "sleepedf78" / "cross_night", True),
    ("mass_sw", RESULTS / "mass_ss3" / "subject_wise", True),
)


def log(message: str) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as fh:
        fh.write(f"{datetime.now().isoformat(timespec='seconds')} {message}\n")


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def pending_work() -> dict:
    """Per-stage (done, total).  Phase-2 stages are done only when the manifest
    carries ``phase2_status == complete``; the frozen stage when ``status`` is
    complete.  Phase 1's ``status`` stays ``complete`` throughout Phase 2, so
    checking the wrong key would report a stage finished while it is still
    training -- that is why the two are separated here."""
    out = {}
    for label, directory, phase2 in STAGES:
        manifests = sorted(directory.glob("*/manifest.json"))
        if not manifests:
            out[label] = (0, 0)
            continue
        key = "phase2_status" if phase2 else "status"
        done = sum(1 for m in manifests
                   if _read(m).get(key) == "complete")
        out[label] = (done, len(manifests))
    return out


def chain_is_running() -> str:
    """Non-empty label naming what is still alive.

    ``pgrep -f`` matches the pattern against the full command line, and this
    script's own path contains neither pattern, and the bracketed first
    character keeps the pattern from matching the pgrep invocation itself.
    """
    for pattern, label in (("[l]aunch_sleep_chain_detached.sh", "chain driver"),
                           ("[r]un_sleep_phase2_eval.py", "phase-2 runner"),
                           ("[r]un_sleep_artifact_eval.py", "frozen runner")):
        result = subprocess.run(["pgrep", "-f", pattern],
                                capture_output=True, text=True)
        if result.stdout.strip():
            return label
    return ""


def main() -> int:
    dry_run = "--dry-run" in sys.argv[1:]
    QUEUE.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return 0  # another watchdog is mid-decision; let it decide

        work = pending_work()
        summary = "  ".join(f"{k}={d}/{t}" for k, (d, t) in work.items())
        remaining = {k: (d, t) for k, (d, t) in work.items() if d < t}

        if not remaining:
            log(f"all stages complete ({summary}); nothing to do")
            return 0

        running = chain_is_running()
        if running:
            log(f"work remains ({summary}) but {running} is alive; leaving it")
            return 0

        if dry_run:
            log(f"DRY RUN: work remains ({summary}), nothing running; "
                f"would relaunch {CHAIN}")
            return 0

        log(f"work remains ({summary}) and nothing is running; relaunching")
        with open(QUEUE / "chain2.log", "a") as out:
            subprocess.Popen(
                ["setsid", "nohup", "bash", str(CHAIN)],
                cwd=str(ROOT), stdin=subprocess.DEVNULL,
                stdout=out, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        log("relaunched " + str(CHAIN))
        return 0


if __name__ == "__main__":
    sys.exit(main())
