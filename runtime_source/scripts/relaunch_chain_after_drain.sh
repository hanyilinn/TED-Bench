#!/usr/bin/env bash
# One-shot: wait until no sleep runner is holding a GPU slot, then start the chain.
#
# Why this exists (2026-09-11): `run_task` in both sleep queue scripts parks while
# it waits for a card that passes the nvidia-smi gate and whose
# `gpu_<n>_slot_1.lock` flock is free, and once the budget runs out it writes
# `status=failed stage=gpu_wait` and hands the task back to xargs -- which never
# re-dispatches it.  Starting the chain while the three surviving runners already
# own all three usable cards would therefore burn that budget with nothing to show.
# Starting it the moment the cards go idle is the only time its workers can each
# take a slot on their first ask.  (The budget is PARK_HOURS, default 24 since
# 2026-09-14; it was 6, which fold_13 exhausted and lost.  Waiting is cheap, a
# handed-back fold is not -- but not waiting at all is still cheaper.)
#
# Mutual exclusion with the cron watchdog is by the watchdog's own lock file, so
# the two can never start a chain at the same time: the watchdog treats a held
# lock as "another watchdog is mid-decision" and returns without acting.  fd 9 is
# deliberately left open across `exec`, so the chain itself inherits the lock and
# keeps the watchdog out for as long as the chain lives; the lock is released
# when the chain process exits, which is exactly when the watchdog should resume
# being able to act.
#
# Restarting this waiter: fd 9 is deliberately NOT close-on-exec, so the `sleep`
# child of the wait loop inherits it too -- and a flock lives on the open file
# description, not on the process.  Killing this script therefore does not free
# the lock immediately; it clears only when the in-flight `sleep 60` (up to 60 s
# later) exits as well.  A replacement started too soon sees a held lock and bows
# out with "lock is held elsewhere", so wait a minute before restarting it.
set -uo pipefail

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
log="$project_root/queue_sleep_chain/chain2.log"
mkdir -p "$project_root/queue_sleep_chain"
logline() { echo "$(date -Is) $*" >> "$log"; }

exec 9>"$project_root/queue_sleep_chain/watchdog.lock"
if ! flock -n 9; then
  logline "drain-waiter: watchdog lock is held elsewhere; leaving the decision to it"
  exit 0
fi

if pgrep -f "[l]aunch_sleep_chain_detached.sh" >/dev/null 2>&1; then
  logline "drain-waiter: a chain driver is already running; nothing to do"
  exit 0
fi

logline "drain-waiter started (pid $$): holding the chain back until the current runners exit"
while pgrep -f "[r]un_sleep_phase2_eval.py" >/dev/null 2>&1 \
   || pgrep -f "[r]un_sleep_artifact_eval.py" >/dev/null 2>&1; do
  sleep 60
done

# Idle cards are not enough -- they have to be able to *take* a runner.  A chain
# started while other jobs fill the cards only parks its workers, and a parked
# worker that exhausts its budget hands its fold back to xargs, which never
# re-dispatches it.  So wait for room as well.  GPU_LIST/MIN_FREE_MIB/WORKERS
# must match what launch_sleep_chain_detached.sh exports.
gpu_list="0 1 2 3"
want_workers=3
min_free_mib=8000


free_report() {
  local out="" free gpu
  for gpu in $gpu_list; do
    free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    out+="gpu$gpu=${free:-?}MiB "
  done
  echo "$out"
}

cards_ready() {
  local ready=0 free
  for gpu in $gpu_list; do
    free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    [[ -n "$free" ]] || continue
    (( free >= min_free_mib )) && ready=$((ready + 1))
  done
  (( ready >= want_workers ))
}

waited=0
while ! cards_ready; do
  waited=$((waited + 1))
  if (( waited % 30 == 0 )); then
    logline "drain-waiter: runners drained but <$want_workers cards have >=${min_free_mib}MiB free -- $(free_report)"
  fi
  sleep 60
done

logline "drain-waiter: all runners drained and $want_workers cards have room ($(free_report)); starting the chain (watchdog lock held)"
exec bash "$project_root/scripts/launch_sleep_chain_detached.sh"
