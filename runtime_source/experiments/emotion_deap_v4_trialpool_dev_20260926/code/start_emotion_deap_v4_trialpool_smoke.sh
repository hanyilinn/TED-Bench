#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v4_trialpool_dev_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
MIX=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926/code/run_emotion_deap_v2_deepconv_mix.py
RUN=$EXP/code/run_emotion_deap_v4_trialpool_dev.py

mkdir -p "$EXP/logs"
if [[ -f "$EXP/smoke.pid" ]] && kill -0 "$(<"$EXP/smoke.pid")" 2>/dev/null; then
  echo "smoke already running: $(<"$EXP/smoke.pid")"
  exit 0
fi
nohup env CUDA_VISIBLE_DEVICES=1 python3 "$RUN" \
  --source-root "$SOURCE" --experiment-root "$EXP" \
  --base-code "$BASE" --mix-code "$MIX" \
  --subjects 0 --folds 0 --device cuda:0 \
  >"$EXP/logs/smoke_sub00_fold0.log" 2>&1 < /dev/null &
echo $! >"$EXP/smoke.pid"
echo "smoke started: $!"
