#!/usr/bin/env bash
set -euo pipefail
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v6_a_ts_ensemble_dev_20260926
mkdir -p "$EXP/logs"
nohup bash "$EXP/code/run_emotion_deap_v6_a_ts_ensemble_dev.sh" \
  >"$EXP/logs/driver.log" 2>&1 </dev/null &
echo $!
