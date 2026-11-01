#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
PLAN="$EXP/code/emotion_faced_v1_joint_va_pilot_plan_20260927.json"
ALLOCATION="$EXP/code/emotion_faced_v1_usable_allocation_20260926.json"
MODEL_ROOT="$EXP/joint_va_pilot_20260927"
ANALYSIS_ROOT="$EXP/analysis_joint_va_pilot_20260927"
LOG_ROOT="$EXP/logs/joint_va_pilot_20260927"

test -f "$EXP/FILTER_FIRST_DEVELOPMENT_CACHE_COMPLETE"
test -f "$PLAN"
test -f "$ALLOCATION"
test -d "$SOURCE"
mkdir -p "$MODEL_ROOT" "$ANALYSIS_ROOT" "$LOG_ROOT"
mapfile -t jobs < <(PYTHONDONTWRITEBYTECODE=1 python3 \
  "$EXP/code/schedule_emotion_faced_v1_joint_va_pilot.py" \
  --plan "$PLAN" --allocation "$ALLOCATION" \
  --output "$ANALYSIS_ROOT/schedule.json")
if (( ${#jobs[@]} != 24 )); then
  echo "Invalid pilot schedule length: ${#jobs[@]}" >&2
  exit 1
fi

pids=()
for entry in "${jobs[@]}"; do
  read -r sid decoder fold gpu <<< "$entry"
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    CUDA_VISIBLE_DEVICES="$gpu" python3 \
    "$EXP/code/run_emotion_faced_v1_joint_va_pilot.py" \
    --source-root "$SOURCE" \
    --cache-root "$EXP/cache_filter_first_development" \
    --allocation "$ALLOCATION" --plan "$PLAN" \
    --output-root "$MODEL_ROOT" \
    --subject "$sid" --decoder "$decoder" --fold "$fold" --device cuda:0 \
    >"$LOG_ROOT/${sid}_${decoder}_fold${fold}.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == 4 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then
      echo 'FACED joint-V/A pilot batch failed; retain and inspect per-fold logs' >&2
      exit 1
    fi
    pids=()
  fi
done

PYTHONDONTWRITEBYTECODE=1 python3 \
  "$EXP/code/analyze_emotion_faced_v1_joint_va_pilot.py" \
  --plan "$PLAN" --allocation "$ALLOCATION" \
  --model-root "$MODEL_ROOT" --output-root "$ANALYSIS_ROOT/final"
touch "$EXP/JOINT_VA_PILOT_COMPLETE"
