#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
nohup bash "$EXP/code/run_emotion_faced_v1_corrected_train_scale.sh" \
  >"$EXP/logs/corrected_train_scale_launcher.log" 2>&1 </dev/null &
echo $!
