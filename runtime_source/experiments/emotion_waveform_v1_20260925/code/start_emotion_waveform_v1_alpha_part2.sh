#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_waveform_v1_20260925
nohup bash "$EXP/code/launch_emotion_waveform_v1_alpha_part2.sh" \
  > "$EXP/logs_dev_alpha/part_2.log" 2>&1 < /dev/null &
echo $! > "$EXP/launch_alpha_part2.pid"
