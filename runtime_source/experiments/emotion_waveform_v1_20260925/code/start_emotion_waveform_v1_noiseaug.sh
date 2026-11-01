#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_waveform_v1_20260925
nohup bash "$EXP/code/launch_emotion_waveform_v1_dev_noiseaug.sh" \
  >"$EXP/launch_dev_noiseaug.log" 2>&1 < /dev/null &
run_pid=$!
printf '%s\n' "$run_pid" >"$EXP/launch_dev_noiseaug.pid"

nohup bash "$EXP/code/watch_emotion_waveform_v1_noiseaug_then_alpha.sh" \
  >"$EXP/watch_noiseaug_then_alpha.log" 2>&1 < /dev/null &
watch_pid=$!
printf '%s\n' "$watch_pid" >"$EXP/watch_noiseaug_then_alpha.pid"
printf 'noiseaug_started pid=%s watcher=%s\n' "$run_pid" "$watch_pid"
