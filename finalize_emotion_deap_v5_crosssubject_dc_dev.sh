#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v5_crosssubject_dc_dev_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py
BASELINE=$ROOT/experiments/emotion_deap_v3_crossfit_20260926/analysis/summary.json
PROTOCOL=$EXP/code/emotion_deap_v5_crosssubject_dc_dev_protocol_20260926.json
ANALYZE=$EXP/code/analyze_emotion_deap_v5_crosssubject_dc_dev.py

for sid in 00 01 05 09 13 14 16 17 21 25 29 30; do
  test -f "$EXP/subject_summaries/sub${sid}.json"
done
test -f "$EXP/logs/analyze_full.log"
test -f "$EXP/code/emotion_deap_v5_analysis_field_fix_20260927.json"
test -f "$EXP/code/emotion_deap_v5_analysis_field_fix_v2_20260927.json"
test -f "$EXP/source_audit_pre_remaining.json"
test -f "$BASELINE"
test -f "$PROTOCOL"

PYTHONDONTWRITEBYTECODE=1 python3 "$ANALYZE" \
  --experiment-root "$EXP" --baseline-summary "$BASELINE" --protocol "$PROTOCOL" \
  >"$EXP/logs/analyze_full_retry2.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 python3 "$AUDIT" --source "$SOURCE" \
  --out "$EXP/source_audit_post_remaining.json" >"$EXP/logs/source_audit_post_remaining.log" 2>&1
cmp "$EXP/source_audit_pre_remaining.json" "$EXP/source_audit_post_remaining.json"
touch "$EXP/DEVELOPMENT_SCREEN_COMPLETE"
