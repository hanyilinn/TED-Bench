#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v5_crosssubject_dc_dev_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
MIX=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926/code/run_emotion_deap_v2_deepconv_mix.py
RUN=$EXP/code/run_emotion_deap_v5_crosssubject_dc_dev.py
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py

mkdir -p "$EXP/logs"
if [[ -f "$EXP/fold0.pid" ]] && kill -0 "$(<"$EXP/fold0.pid")" 2>/dev/null; then
  echo "fold0 already running: $(<"$EXP/fold0.pid")"
  exit 0
fi
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_before.json" \
  >"$EXP/logs/source_audit_before.log" 2>&1
nohup env CUDA_VISIBLE_DEVICES=3 python3 "$RUN" \
  --source-root "$SOURCE" --experiment-root "$EXP" \
  --base-code "$BASE" --mix-code "$MIX" \
  --fold-id 0 --device cuda:0 \
  >"$EXP/logs/fold0.log" 2>&1 < /dev/null &
echo $! >"$EXP/fold0.pid"
echo "fold0 started: $!"
