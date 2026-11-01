#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_deap_v1_20260926"

nohup bash "$EXP/launch_emotion_deap_v1_dev.sh" \
  >"$EXP/log_dev_launcher.log" 2>&1 &
printf '%s\n' "$!" >"$EXP/launch_dev.pid"
nohup bash "$EXP/watch_emotion_deap_v1_dev.sh" \
  >"$EXP/log_dev_watcher.log" 2>&1 &
printf '%s\n' "$!" >"$EXP/watch_dev.pid"
printf 'launched train=%s watcher=%s\n' \
  "$(cat "$EXP/launch_dev.pid")" "$(cat "$EXP/watch_dev.pid")"
