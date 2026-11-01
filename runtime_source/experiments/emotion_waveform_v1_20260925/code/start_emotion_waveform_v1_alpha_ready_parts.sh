#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_waveform_v1_20260925
nohup bash "$EXP/code/launch_emotion_waveform_v1_alpha_ready_parts.sh" \
  > "$EXP/launch_alpha_ready_parts.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$EXP/launch_alpha_ready_parts.pid"
printf 'alpha_ready_parts_started pid=%s\n' "$pid"
