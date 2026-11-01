#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
mkdir -p "$EXP/logs/fixed_epoch_dev"
if [[ ! -e "$EXP/DEVELOPMENT_CLEAN_ANALYSIS_COMPLETE" ]]; then
  echo "Original development clean analysis must complete first" >&2
  exit 1
fi
subjects=(sub-000 sub-001 sub-006 sub-041 sub-044 sub-051 sub-053 sub-055
          sub-057 sub-070 sub-071 sub-088 sub-089 sub-091 sub-093 sub-099
          sub-100 sub-108 sub-115 sub-119)
arms=(clean augmented)
families=(V_TS A_TS V_DC A_DC)
pids=()
job=0
for arm in "${arms[@]}"; do
  for family in "${families[@]}"; do
    for sid in "${subjects[@]}"; do
      gpu=$((job % 4))
      PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$gpu python3 \
        "$EXP/code/run_emotion_faced_v1_fixed_epoch_dev.py" \
        --source-root "$SOURCE" \
        --cache-root "$EXP/cache_development_canonical" \
        --variant-root "$EXP/variant_development_canonical" \
        --development-allocation "$ALLOCATION" \
        --output-root "$EXP/models_fixed_epoch_dev" \
        --subject "$sid" --family "$family" --arm "$arm" --device cuda:0 \
        >"$EXP/logs/fixed_epoch_dev/${arm}_${family}_${sid}.log" 2>&1 &
      pids+=("$!")
      job=$((job+1))
      if (( ${#pids[@]} == 4 )); then
        status=0
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        if (( status != 0 )); then exit 1; fi
        pids=()
      fi
    done
  done
done
python3 "$EXP/code/analyze_emotion_faced_v1_fixed_epoch_dev.py" \
  --model-root "$EXP/models_fixed_epoch_dev" \
  --within-summary "$EXP/analysis_development_clean_cv/summary.json" \
  --development-allocation "$ALLOCATION" \
  --output-root "$EXP/analysis_fixed_epoch_dev"
touch "$EXP/FIXED_EPOCH_DEVELOPMENT_COMPLETE"
