#!/usr/bin/env bash
set -u
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_v2_a_matched_concat_20260926
mkdir -p "$EXP/logs"
nohup bash "$EXP/code/run_emotion_deap_v2_a_matched_concat_dev.sh" \
  >"$EXP/logs/driver.log" 2>&1 &
echo $!
