#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_waveform_v1_20260925
while [[ ! -s "$EXP/launch_dev_hyper.pid" ]]; do sleep 30; done
pid=$(cat "$EXP/launch_dev_hyper.pid")
while kill -0 "$pid" 2>/dev/null; do sleep 30; done

nohup bash "$EXP/code/launch_emotion_waveform_v1_hyper_alpha.sh" \
  > "$EXP/launch_dev_hyper_alpha.log" 2>&1 < /dev/null &
alpha_pid=$!
printf '%s\n' "$alpha_pid" > "$EXP/launch_dev_hyper_alpha.pid"
printf 'hyper_alpha_started pid=%s\n' "$alpha_pid"
