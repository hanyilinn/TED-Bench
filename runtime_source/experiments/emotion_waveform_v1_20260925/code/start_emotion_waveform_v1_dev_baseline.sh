#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
mkdir -p "$EXP/code"
cp "$EXP/code/emotion_waveform_v1_protocol.json" "$EXP/protocol.json"
sha256sum \
  "$EXP/protocol.json" \
  "$EXP/code/run_emotion_waveform_v1.py" \
  "$EXP/code/launch_emotion_waveform_v1_dev_baseline.sh" \
  > "$EXP/code_sha256.txt"

nohup bash "$EXP/code/launch_emotion_waveform_v1_dev_baseline.sh" \
  > "$EXP/launch_dev_baseline.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$EXP/launch_dev_baseline.pid"
printf 'started pid=%s exp=%s\n' "$pid" "$EXP"
