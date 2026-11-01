#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
test -f "$EXP/FILTER_FIRST_DEVELOPMENT_CACHE_COMPLETE"
nohup bash "$EXP/code/run_emotion_faced_v1_filter_first_clean_screen.sh" \
  >"$EXP/logs/filter_first_clean_screen_launcher.log" 2>&1 </dev/null &
echo "filter_first_clean_screen_pid=$!"
