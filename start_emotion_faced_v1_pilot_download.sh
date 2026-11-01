#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
mkdir -p "$EXP/logs"
nohup bash "$EXP/code/download_emotion_faced_v1_pilot.sh" \
  >"$EXP/logs/download_driver.log" 2>&1 </dev/null &
echo $!
