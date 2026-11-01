#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
test -f "$EXP/FILTER_FIRST_CLEAN_SCREEN_COMPLETE"
mkdir -p "$EXP/logs/factorial_clean_dev" "$EXP/models_factorial_clean_dev" "$EXP/analysis_factorial_clean_dev"
mapfile -t jobs < <(PYTHONDONTWRITEBYTECODE=1 python3 \
  "$EXP/code/schedule_emotion_faced_v1_factorial_clean_dev.py" \
  --allocation "$ALLOCATION" \
  --output "$EXP/analysis_factorial_clean_dev/schedule.json")
if (( ${#jobs[@]} != 320 )); then
  echo "Invalid factorial schedule length: ${#jobs[@]}" >&2
  exit 1
fi
pids=()
for entry in "${jobs[@]}"; do
  read -r sid family config gpu <<< "$entry"
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    CUDA_VISIBLE_DEVICES=$gpu python3 \
    "$EXP/code/run_emotion_faced_v1_factorial_clean_dev.py" \
    --source-root "$SOURCE" \
    --cache-root "$EXP/cache_filter_first_development" \
    --allocation "$ALLOCATION" \
    --output-root "$EXP/models_factorial_clean_dev" \
    --subject "$sid" --family "$family" --config "$config" --device cuda:0 \
    >"$EXP/logs/factorial_clean_dev/${config}_${family}_${sid}.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == 4 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then
      echo 'FACED factorial batch failed; inspect per-job logs' >&2
      exit 1
    fi
    pids=()
  fi
done
PYTHONDONTWRITEBYTECODE=1 python3 \
  "$EXP/code/analyze_emotion_faced_v1_factorial_clean_dev.py" \
  --model-root "$EXP/models_factorial_clean_dev" \
  --corrected-screen "$EXP/analysis_filter_first_clean_screen/summary.json" \
  --allocation "$ALLOCATION" \
  --output-root "$EXP/analysis_factorial_clean_dev"
touch "$EXP/FACTORIAL_CLEAN_DEV_COMPLETE"
