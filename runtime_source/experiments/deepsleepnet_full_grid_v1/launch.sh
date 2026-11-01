#!/usr/bin/env bash
set -euo pipefail

project=/data2/ylhan2026/09_Benchmark_EEGDenoise
experiment="$project/experiments/deepsleepnet_full_grid_v1"
queue="$experiment/run_sleep_deepsleepnet_residual_queue_v1.py"
log="$experiment/logs/scheduler.nohup.log"
pidfile="$experiment/logs/scheduler.pid"

mkdir -p "$experiment/logs"
if pgrep -f "$queue" >/dev/null 2>&1; then
  echo "queue already running"
  pgrep -af "$queue"
  exit 0
fi

cd "$project"
nohup python3 "$queue" >"$log" 2>&1 </dev/null &
pid=$!
echo "$pid" >"$pidfile"
sleep 3
if ! kill -0 "$pid" 2>/dev/null; then
  echo "queue failed during launch"
  tail -100 "$log"
  exit 1
fi
echo "launched pid=$pid log=$log"
