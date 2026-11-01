#!/usr/bin/env bash
set -u
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_v3_crossfit_20260926
nohup bash "$EXP/run_emotion_deap_v3_crossfit_folds12.sh" \
  >"$EXP/folds12_driver.log" 2>&1 < /dev/null &
echo $! >"$EXP/folds12_driver.pid"
echo $!
