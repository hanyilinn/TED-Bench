#!/usr/bin/env bash
set -u
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926
mkdir -p "$EXP/logs"
nohup bash "$EXP/code/run_emotion_deap_v2_deepconv_mix_dev.sh" \
  >"$EXP/logs/driver.log" 2>&1 &
echo $!
