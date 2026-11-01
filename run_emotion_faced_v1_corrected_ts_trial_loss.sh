#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
test -f "$EXP/FILTER_FIRST_CLEAN_SCREEN_COMPLETE"
mkdir -p "$EXP/logs/corrected_ts_trial_loss" "$EXP/models_corrected_ts_trial_loss"
subjects=(sub-000 sub-001 sub-006 sub-041 sub-044 sub-051 sub-053 sub-055
          sub-057 sub-070 sub-071 sub-088 sub-089 sub-091 sub-093 sub-099
          sub-100 sub-108 sub-115 sub-119)
pids=()
job=0
for family in V_TS A_TS; do
  for sid in "${subjects[@]}"; do
    gpu=$((job % 4))
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      CUDA_VISIBLE_DEVICES=$gpu python3 \
      "$EXP/code/run_emotion_faced_v1_trial_level_loss.py" \
      --scope corrected_ts_full_development \
      --source-root "$SOURCE" \
      --cache-root "$EXP/cache_filter_first_development" \
      --development-allocation "$ALLOCATION" \
      --output-root "$EXP/models_corrected_ts_trial_loss" \
      --subject "$sid" --family "$family" --device cuda:0 \
      >"$EXP/logs/corrected_ts_trial_loss/${family}_${sid}.log" 2>&1 &
    pids+=("$!")
    job=$((job + 1))
    if (( ${#pids[@]} == 4 )); then
      status=0
      for pid in "${pids[@]}"; do wait "$pid" || status=1; done
      if (( status != 0 )); then
        echo 'Corrected TS trial-loss batch failed; inspect per-subject logs' >&2
        exit 1
      fi
      pids=()
    fi
  done
done
PYTHONDONTWRITEBYTECODE=1 python3 \
  "$EXP/code/analyze_emotion_faced_v1_corrected_ts_trial_loss.py" \
  --model-root "$EXP/models_corrected_ts_trial_loss" \
  --corrected-screen "$EXP/analysis_filter_first_clean_screen/summary.json" \
  --allocation "$ALLOCATION" \
  --output-root "$EXP/analysis_corrected_ts_trial_loss"
touch "$EXP/CORRECTED_TS_TRIAL_LOSS_COMPLETE"
