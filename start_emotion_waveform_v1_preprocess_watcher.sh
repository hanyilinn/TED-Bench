#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_waveform_v1_20260925
nohup bash "$EXP/code/watch_emotion_waveform_v1_alpha_then_preprocess.sh" \
  > "$EXP/watch_alpha_then_preprocess.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$EXP/watch_alpha_then_preprocess.pid"
printf 'preprocess_watcher_started pid=%s\n' "$pid"
