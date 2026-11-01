#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_v4_trialpool_dev_20260926
mkdir -p "$EXP/logs"
if [[ -f "$EXP/driver.pid" ]] && kill -0 "$(<"$EXP/driver.pid")" 2>/dev/null; then
  echo "driver already running: $(<"$EXP/driver.pid")"
  exit 0
fi
nohup bash "$EXP/code/run_emotion_deap_v4_trialpool_full.sh" \
  >"$EXP/logs/driver.log" 2>&1 < /dev/null &
echo $! >"$EXP/driver.pid"
echo "driver started: $!"
