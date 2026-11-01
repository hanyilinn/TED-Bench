#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_rescnn_ct_exploratory_20260927
mkdir -p "$EXP/logs"
if [[ -e "$EXP/driver.pid" ]] && kill -0 "$(cat "$EXP/driver.pid")" 2>/dev/null; then
  echo "Existing adaptation driver: $(cat "$EXP/driver.pid")"
  exit 0
fi
nohup bash "$EXP/code/run_emotion_deap_rescnn_ct_train.sh" \
  >"$EXP/logs/driver.log" 2>&1 < /dev/null &
echo $! >"$EXP/driver.pid"
echo "Started adaptation driver: $!"
