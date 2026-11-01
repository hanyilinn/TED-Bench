#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
nohup bash "$EXP/code/run_emotion_faced_v1_factorial_clean_dev.sh" \
  >"$EXP/logs/factorial_clean_dev_launcher.log" 2>&1 </dev/null &
echo $!
