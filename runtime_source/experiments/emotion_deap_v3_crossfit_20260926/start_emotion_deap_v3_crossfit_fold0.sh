#!/usr/bin/env bash
set -u
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_v3_crossfit_20260926
mkdir -p "$EXP"
nohup bash "$EXP/run_emotion_deap_v3_crossfit_fold0.sh" \
  >"$EXP/fold0_driver.log" 2>&1 < /dev/null &
echo $! >"$EXP/fold0_driver.pid"
echo $!
