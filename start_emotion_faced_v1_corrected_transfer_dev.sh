#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
if pgrep -af 'run_emotion_faced_v1_corrected_transfer_dev.sh' | grep -v pgrep >/dev/null; then
  echo 'corrected-transfer launcher already running' >&2
  exit 1
fi
nohup bash "$EXP/code/run_emotion_faced_v1_corrected_transfer_dev.sh" \
  >"$EXP/logs/corrected_transfer_dev_20260927_launcher.log" 2>&1 </dev/null &
echo $!
