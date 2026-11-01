#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_v5_crosssubject_dc_dev_20260926
if pgrep -af '^bash /data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_v5_crosssubject_dc_dev_20260926/code/run_emotion_deap_v5_remaining_folds.sh$' >/dev/null; then
  echo 'DEAP v5 remaining-fold launcher already running' >&2
  exit 1
fi
nohup bash "$EXP/code/run_emotion_deap_v5_remaining_folds.sh" \
  >"$EXP/logs/remaining_folds_launcher.log" 2>&1 </dev/null &
echo $!
