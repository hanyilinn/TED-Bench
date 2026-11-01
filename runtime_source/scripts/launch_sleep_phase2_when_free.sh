#!/usr/bin/env bash
# Wait for the P0b grid queue to drain, then start the sleep Phase-2 queue.
#
# Both queues contend for the same three GPUs and the host cannot take more than
# three concurrent runners (six once OOM-killed the machine), so the long
# Phase-2 stage starts only once the short grid replays are done.
#
# Usage: nohup scripts/launch_sleep_phase2_when_free.sh [STAGE...] &
set -uo pipefail

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
stages="${*:-edf_sw}"

log="$project_root/queue_sleep_phase2/launcher.log"
mkdir -p "$project_root/queue_sleep_phase2"

drain_polls=0
while :; do
  # Bracket trick: pgrep runs under a `sh -c` wrapper that carries the pattern
  # in its own cmdline, so a literal pattern matches itself and never drains.
  running=$(pgrep -fc "[s]cripts/sleep_replay_predictions.py" || true)
  if [[ "${running:-0}" == "0" ]]; then
    echo "$(date -Is) P0b replay queue drained after $drain_polls polls" >> "$log"
    break
  fi
  drain_polls=$((drain_polls + 1))
  sleep 120
done

echo "$(date -Is) starting sleep phase-2 queue stages='$stages'" >> "$log"
STAGE="$stages" WORKERS=3 SLOTS_PER_GPU=1 MIN_FREE_MIB=4800 MAX_UTIL_PCT=90 \
  bash "$project_root/scripts/run_sleep_phase2_queue.sh" >> "$log" 2>&1
echo "$(date -Is) sleep phase-2 queue exited rc=$?" >> "$log"
