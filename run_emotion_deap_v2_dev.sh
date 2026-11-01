#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_deap_v2_20260926"
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
RUN="$EXP/code/run_emotion_deap_v2.py"
BASE_CODE="$ROOT/experiments/emotion_deap_v1_20260926/code"
AUDIT="$BASE_CODE/audit_deap_readonly.py"
WORKERS=8

mkdir -p "$EXP/logs_dev"
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit.json"

TASKS=(
  "noise_augmented:none:0" "denoiser_aware:EEGDnet:0"
  "denoiser_aware:EEGIFNet:0" "denoiser_aware:SimpleCNN:0"
  "noise_augmented:none:14" "denoiser_aware:EEGDnet:14"
  "denoiser_aware:EEGIFNet:14" "denoiser_aware:SimpleCNN:14"
  "noise_augmented:none:16" "denoiser_aware:EEGDnet:16"
  "denoiser_aware:EEGIFNet:16" "denoiser_aware:SimpleCNN:16"
  "noise_augmented:none:30" "denoiser_aware:EEGDnet:30"
  "denoiser_aware:EEGIFNet:30" "denoiser_aware:SimpleCNN:30"
)

worker_run() {
  local worker="$1"
  local gpu=$((worker % 4))
  local index task protocol denoiser subject
  for ((index=worker; index<${#TASKS[@]}; index+=WORKERS)); do
    task="${TASKS[$index]}"
    IFS=: read -r protocol denoiser subject <<<"$task"
    if [[ "$protocol" == "denoiser_aware" ]]; then
      CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 python3 "$RUN" \
        --stage train-eval --source-root "$SOURCE" --experiment-root "$EXP" \
        --base-code "$BASE_CODE" --subjects "$subject" --protocol "$protocol" \
        --denoiser "$denoiser" --device cuda:0
    else
      CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 python3 "$RUN" \
        --stage train-eval --source-root "$SOURCE" --experiment-root "$EXP" \
        --base-code "$BASE_CODE" --subjects "$subject" --protocol "$protocol" \
        --device cuda:0
    fi
  done
}

pids=()
for ((worker=0; worker<WORKERS; worker++)); do
  worker_run "$worker" >"$EXP/logs_dev/worker${worker}.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=1
done
if [[ "$rc" -ne 0 ]]; then
  echo "one or more v2 development workers failed" >&2
  exit "$rc"
fi

python3 "$RUN" --stage analyze --source-root "$SOURCE" \
  --experiment-root "$EXP" --base-code "$BASE_CODE" \
  --subjects 0 14 16 30 --device cpu >"$EXP/logs_dev/analyze.log" 2>&1
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after_dev.json"
cmp "$EXP/source_audit.json" "$EXP/source_audit_after_dev.json"
date -Iseconds > "$EXP/dev_complete.txt"
