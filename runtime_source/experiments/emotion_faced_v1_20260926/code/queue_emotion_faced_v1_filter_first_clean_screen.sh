#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
CACHE_PID=2081331
for attempt in {1..120}; do
  if [[ -f "$EXP/FILTER_FIRST_DEVELOPMENT_CACHE_COMPLETE" ]]; then
    echo '[queue] corrected 20-subject cache quality passed; launching clean-only screen'
    exec bash "$EXP/code/run_emotion_faced_v1_filter_first_clean_screen.sh"
  fi
  if ! kill -0 "$CACHE_PID" 2>/dev/null; then
    echo '[queue] cache launcher ended without the quality marker; no model launched' >&2
    exit 1
  fi
  sleep 30
done
echo '[queue] timed out waiting for corrected cache; no model launched' >&2
exit 1
