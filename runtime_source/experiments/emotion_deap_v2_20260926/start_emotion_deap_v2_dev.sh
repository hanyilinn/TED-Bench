#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_v2_20260926
PIDFILE="$EXP/dev_driver.pid"
if [[ -f "$PIDFILE" ]]; then
  old_pid="$(cat "$PIDFILE")"
  if kill -0 "$old_pid" 2>/dev/null; then
    echo "v2 development driver already running: $old_pid"
    exit 0
  fi
fi
nohup bash "$EXP/run_emotion_deap_v2_dev.sh" \
  >"$EXP/log_dev_driver.log" 2>&1 </dev/null &
pid="$!"
echo "$pid" > "$PIDFILE"
sleep 1
kill -0 "$pid"
echo "v2 development driver started: $pid"
