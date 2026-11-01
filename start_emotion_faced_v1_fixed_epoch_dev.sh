#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
nohup bash "$EXP/code/run_emotion_faced_v1_fixed_epoch_dev.sh" \
  >"$EXP/logs/fixed_epoch_dev_launcher.log" 2>&1 </dev/null &
echo $!
