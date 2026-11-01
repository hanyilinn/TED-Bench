#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
python3 "$EXP/code/audit_deap_readonly.py" --source "$SOURCE" \
  --out "$EXP/source_audit_after_confirmation.json"
cmp "$EXP/source_audit.json" "$EXP/source_audit_after_confirmation.json"
date -Iseconds > "$EXP/confirmation_complete.txt"
echo "confirmation source audit matched"
