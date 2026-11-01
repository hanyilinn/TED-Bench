#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_waveform_v1_20260925
nohup bash "$EXP/code/launch_emotion_waveform_v1_dev_preprocess.sh" \
  > "$EXP/launch_dev_preprocess.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$EXP/launch_dev_preprocess.pid"
printf 'preprocess_started pid=%s\n' "$pid"
