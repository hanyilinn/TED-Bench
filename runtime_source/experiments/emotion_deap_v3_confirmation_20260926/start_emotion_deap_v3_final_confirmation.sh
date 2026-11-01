#!/usr/bin/env bash
set -u
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_v3_confirmation_20260926
mkdir -p "$EXP"
nohup bash "$EXP/run_emotion_deap_v3_final_confirmation.sh" \
  >"$EXP/driver.log" 2>&1 < /dev/null &
echo $! >"$EXP/driver.pid"
echo $!
