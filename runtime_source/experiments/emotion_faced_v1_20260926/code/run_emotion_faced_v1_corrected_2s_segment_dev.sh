#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION="$EXP/code/emotion_faced_v1_usable_allocation_20260926.json"
AMENDMENT="$EXP/code/emotion_faced_v1_corrected_2s_segment_dev_amendment_20260927.json"
MODEL_ROOT="$EXP/models_corrected_2s_segment_dev_20260927"
ANALYSIS_ROOT="$EXP/analysis_corrected_2s_segment_dev_20260927"
LOG_ROOT="$EXP/logs/corrected_2s_segment_dev_20260927"

test -f "$EXP/FILTER_FIRST_CLEAN_SCREEN_COMPLETE"
test -f "$EXP/FACTORIAL_CLEAN_DEV_COMPLETE"
test -d "$SOURCE"
mkdir -p "$LOG_ROOT" "$MODEL_ROOT" "$ANALYSIS_ROOT"
mapfile -t jobs < <(PYTHONDONTWRITEBYTECODE=1 python3 \
  "$EXP/code/schedule_emotion_faced_v1_corrected_2s_segment_dev.py" \
  --allocation "$ALLOCATION" --amendment "$AMENDMENT" \
  --output "$ANALYSIS_ROOT/schedule.json")
if (( ${#jobs[@]} != 80 )); then
  echo "Invalid 2-s development schedule length: ${#jobs[@]}" >&2
  exit 1
fi

pids=()
for entry in "${jobs[@]}"; do
  read -r sid family gpu <<< "$entry"
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    CUDA_VISIBLE_DEVICES="$gpu" python3 \
    "$EXP/code/run_emotion_faced_v1_corrected_2s_segment_dev.py" \
    --source-root "$SOURCE" \
    --cache-root "$EXP/cache_filter_first_development" \
    --allocation "$ALLOCATION" --amendment "$AMENDMENT" \
    --output-root "$MODEL_ROOT" --subject "$sid" --family "$family" \
    --device cuda:0 \
    >"$LOG_ROOT/${family}_${sid}.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == 4 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then
      echo 'FACED 2-s development batch failed; inspect individual logs and partial checkpoints' >&2
      exit 1
    fi
    pids=()
  fi
done

PYTHONDONTWRITEBYTECODE=1 python3 \
  "$EXP/code/analyze_emotion_faced_v1_corrected_2s_segment_dev.py" \
  --model-root "$MODEL_ROOT" \
  --control-root "$EXP/models_factorial_clean_dev" \
  --corrected-screen "$EXP/analysis_filter_first_clean_screen/summary.json" \
  --allocation "$ALLOCATION" --amendment "$AMENDMENT" \
  --schedule "$ANALYSIS_ROOT/schedule.json" \
  --output-root "$ANALYSIS_ROOT/final"
touch "$EXP/CORRECTED_2S_SEGMENT_DEV_COMPLETE"
