#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
test -f "$EXP/FILTER_FIRST_DEVELOPMENT_CACHE_COMPLETE"
mkdir -p "$EXP/logs/filter_first_clean_screen"
subjects=(sub-000 sub-001 sub-006 sub-041 sub-044 sub-051 sub-053 sub-055
          sub-057 sub-070 sub-071 sub-088 sub-089 sub-091 sub-093 sub-099
          sub-100 sub-108 sub-115 sub-119)
pids=()
job=0
for family in V_TS A_TS V_DC A_DC; do
  for sid in "${subjects[@]}"; do
    gpu=$((job % 4))
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      CUDA_VISIBLE_DEVICES=$gpu python3 \
      "$EXP/code/run_emotion_faced_v1_fixed_epoch_dev.py" \
      --source-root "$SOURCE" \
      --cache-root "$EXP/cache_filter_first_development" \
      --variant-root "$EXP/variant_development_late32" \
      --development-allocation "$ALLOCATION" \
      --output-root "$EXP/models_filter_first_fixed_epoch" \
      --subject "$sid" --family "$family" --arm clean --device cuda:0 \
      >"$EXP/logs/filter_first_clean_screen/${family}_${sid}.log" 2>&1 &
    pids+=("$!")
    job=$((job + 1))
    if (( ${#pids[@]} == 4 )); then
      status=0
      for pid in "${pids[@]}"; do wait "$pid" || status=1; done
      if (( status != 0 )); then
        echo 'Corrected clean-screen model failed; inspect per-family logs' >&2
        exit 1
      fi
      pids=()
    fi
  done
done
PYTHONDONTWRITEBYTECODE=1 python3 \
  "$EXP/code/analyze_emotion_faced_v1_filter_first_clean_screen.py" \
  --allocation "$ALLOCATION" \
  --quality-summary "$EXP/analysis_filter_first_quality/summary.json" \
  --model-root "$EXP/models_filter_first_fixed_epoch" \
  --old-model-root "$EXP/models_fixed_epoch_late32" \
  --output-root "$EXP/analysis_filter_first_clean_screen"
touch "$EXP/FILTER_FIRST_CLEAN_SCREEN_COMPLETE"
