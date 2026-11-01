#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v10_dc_dropout_dev_20260927
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
RUN=$EXP/run_emotion_deap_v10_dc_dropout_dev.py
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py
mkdir -p "$EXP/logs"

if [[ "${1:-}" != "--worker" ]]; then
  nohup bash "$0" --worker >"$EXP/logs/orchestrator.log" 2>&1 </dev/null &
  echo "launched PID $!; log $EXP/logs/orchestrator.log"
  exit 0
fi

trap 'touch "$EXP/FAILED"' ERR
test -f "$EXP/protocol.json"
test -f "$RUN"
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_before.json"

lane() {
  local gpu=$1
  shift
  local subject
  for subject in "$@"; do
    CUDA_VISIBLE_DEVICES="$gpu" python3 "$RUN" \
      --subject "$subject" --device cuda:0 \
      >"$EXP/logs/train_eval_sub${subject}.log" 2>&1
  done
}

lane 0 0 1 5 & p0=$!
lane 1 14 9 13 & p1=$!
lane 2 16 17 21 & p2=$!
lane 3 30 25 29 & p3=$!
wait "$p0"
wait "$p1"
wait "$p2"
wait "$p3"

python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after.json"
cmp "$EXP/source_audit_before.json" "$EXP/source_audit_after.json"
touch "$EXP/COMPLETE"
echo "DEAP v10 A_DC dropout development screen complete"
