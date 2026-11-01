#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
nohup bash "$EXP/code/run_emotion_faced_v1_raw32_technical_pilot.sh" \
  >"$EXP/logs/raw32_technical_pilot_launcher.log" 2>&1 </dev/null &
echo $!
