#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
RUN="$EXP/code/run_emotion_deap_v1.py"
ALPHA_SUMMARY="$EXP/analysis_dev/summary.json"
AUDIT="$EXP/code/audit_deap_readonly.py"
SUBJECTS=(1 2 3 4 5 6 7 8 9 10 11 12 13 15 17 18 19 20 21 22 23 24 25 26 27 28 29 31)
WORKERS=8

mkdir -p "$EXP/logs_confirmation"

train_worker() {
  local worker="$1"
  local gpu=$((worker % 4))
  local index subject endpoint decoder
  for ((index=worker; index<${#SUBJECTS[@]}; index+=WORKERS)); do
    subject="${SUBJECTS[$index]}"
    for endpoint in V A; do
      for decoder in TSception DeepConvNet; do
        CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 python3 "$RUN" \
          --stage train --source-root "$SOURCE" --experiment-root "$EXP" \
          --subjects "$subject" --endpoint "$endpoint" --decoder "$decoder" \
          --device cuda:0
      done
    done
  done
}

train_pids=()
for ((worker=0; worker<WORKERS; worker++)); do
  train_worker "$worker" >"$EXP/logs_confirmation/train_worker${worker}.log" 2>&1 &
  train_pids+=("$!")
done
for pid in "${train_pids[@]}"; do
  wait "$pid"
done
date -Iseconds > "$EXP/confirmation_training_complete.txt"

eval_worker() {
  local worker="$1"
  local gpu=$((worker % 4))
  local index subject
  for ((index=worker; index<${#SUBJECTS[@]}; index+=WORKERS)); do
    subject="${SUBJECTS[$index]}"
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 python3 "$RUN" \
      --stage eval --source-root "$SOURCE" --experiment-root "$EXP" \
      --subjects "$subject" --device cuda:0 --fixed-alpha-from "$ALPHA_SUMMARY"
  done
}

eval_pids=()
for ((worker=0; worker<WORKERS; worker++)); do
  eval_worker "$worker" >"$EXP/logs_confirmation/eval_worker${worker}.log" 2>&1 &
  eval_pids+=("$!")
done
for pid in "${eval_pids[@]}"; do
  wait "$pid"
done
date -Iseconds > "$EXP/confirmation_evaluation_complete.txt"

python3 "$RUN" --stage analyze-confirmation --source-root "$SOURCE" \
  --experiment-root "$EXP" --subjects "${SUBJECTS[@]}" --device cpu \
  >"$EXP/logs_confirmation/analyze.log" 2>&1

python3 "$AUDIT" --source "$SOURCE" \
  --out "$EXP/source_audit_after_confirmation.json"
cmp "$EXP/source_audit.json" "$EXP/source_audit_after_confirmation.json"
date -Iseconds > "$EXP/confirmation_complete.txt"
