#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
TAG=sh4k_b02_id5_v1

nohup bash "$EXP/launch_emotion_waveform_v1_taskft.sh" \
  >"$EXP/log_taskft_${TAG}_launcher.log" 2>&1 &
printf '%s\n' "$!" >"$EXP/launch_taskft_${TAG}.pid"
nohup bash "$EXP/watch_emotion_waveform_v1_taskft_then_alpha.sh" \
  >"$EXP/log_taskft_${TAG}_watcher.log" 2>&1 &
printf '%s\n' "$!" >"$EXP/watch_taskft_${TAG}.pid"
printf 'launched taskft=%s watcher=%s\n' \
  "$(cat "$EXP/launch_taskft_${TAG}.pid")" \
  "$(cat "$EXP/watch_taskft_${TAG}.pid")"
