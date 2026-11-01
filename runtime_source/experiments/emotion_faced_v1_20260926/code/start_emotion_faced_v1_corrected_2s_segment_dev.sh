#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
if pgrep -af '^bash /data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926/code/run_emotion_faced_v1_corrected_2s_segment_dev.sh$' >/dev/null; then
  echo '2-s development launcher already running' >&2
  exit 1
fi
nohup bash "$EXP/code/run_emotion_faced_v1_corrected_2s_segment_dev.sh" \
  >"$EXP/logs/corrected_2s_segment_dev_20260927_launcher.log" 2>&1 </dev/null &
echo $!
