#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v5_crosssubject_dc_dev_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
MIX=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926/code/run_emotion_deap_v2_deepconv_mix.py
RUN=$EXP/code/run_emotion_deap_v5_crosssubject_dc_dev.py
ANALYZE=$EXP/code/analyze_emotion_deap_v5_crosssubject_dc_dev.py
PROTOCOL=$EXP/code/emotion_deap_v5_crosssubject_dc_dev_protocol_20260926.json
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py
BASELINE=$ROOT/experiments/emotion_deap_v3_crossfit_20260926/analysis/summary.json

for sid in 00 14 16 30; do test -f "$EXP/subject_summaries/sub${sid}.json"; done
test -f "$EXP/source_audit_before.json"
test -f "$EXP/source_audit_after.json"
cmp "$EXP/source_audit_before.json" "$EXP/source_audit_after.json"
test -f "$BASELINE"
test -f "$PROTOCOL"
test -d "$SOURCE"
mkdir -p "$EXP/logs" "$EXP/analysis_dev"
PYTHONDONTWRITEBYTECODE=1 python3 "$AUDIT" --source "$SOURCE" \
  --out "$EXP/source_audit_pre_remaining.json" >"$EXP/logs/source_audit_pre_remaining.log" 2>&1
cmp "$EXP/source_audit_before.json" "$EXP/source_audit_pre_remaining.json"

pids=()
for fold in 1 2; do
  gpu=0
  if (( fold == 2 )); then gpu=2; fi
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    CUDA_VISIBLE_DEVICES="$gpu" python3 "$RUN" \
    --source-root "$SOURCE" --experiment-root "$EXP" \
    --base-code "$BASE" --mix-code "$MIX" \
    --fold-id "$fold" --device cuda:0 \
    >"$EXP/logs/fold${fold}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then
  echo 'DEAP v5 remaining fold failed; inspect logs and partial checkpoints' >&2
  exit 1
fi

PYTHONDONTWRITEBYTECODE=1 python3 "$ANALYZE" \
  --experiment-root "$EXP" --baseline-summary "$BASELINE" --protocol "$PROTOCOL" \
  >"$EXP/logs/analyze_full.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 python3 "$AUDIT" --source "$SOURCE" \
  --out "$EXP/source_audit_post_remaining.json" >"$EXP/logs/source_audit_post_remaining.log" 2>&1
cmp "$EXP/source_audit_pre_remaining.json" "$EXP/source_audit_post_remaining.json"
touch "$EXP/DEVELOPMENT_SCREEN_COMPLETE"
