#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
mkdir -p "$EXP/logs/crosssubject_dev" "$EXP/variant_development_canonical"
if [[ ! -e "$EXP/DEVELOPMENT_CLEAN_ANALYSIS_COMPLETE" ]]; then
  echo "Within-subject development analysis must complete first" >&2
  exit 1
fi
for sid in sub-000 sub-001 sub-041; do
  for suffix in npz json; do
    target=$EXP/variant_development_canonical/$sid.$suffix
    if [[ ! -e "$target" ]]; then
      ln -s "../variant_pilot_canonical/$sid.$suffix" "$target"
    fi
  done
done
arms=(clean augmented)
families=(V_TS A_TS V_DC A_DC)
pids=()
job=0
for arm in "${arms[@]}"; do
  for family in "${families[@]}"; do
    for fold in 0 1 2 3; do
      gpu=$((job % 4))
      PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$gpu python3 \
        "$EXP/code/run_emotion_faced_v1_crosssubject_dev.py" \
        --source-root "$SOURCE" \
        --cache-root "$EXP/cache_development_canonical" \
        --variant-root "$EXP/variant_development_canonical" \
        --development-allocation "$ALLOCATION" \
        --output-root "$EXP/models_crosssubject_dev" \
        --arm "$arm" --family "$family" --fold "$fold" --device cuda:0 \
        >"$EXP/logs/crosssubject_dev/${arm}_${family}_fold${fold}.log" 2>&1 &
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
python3 "$EXP/code/analyze_emotion_faced_v1_crosssubject_dev.py" \
  --cross-root "$EXP/models_crosssubject_dev" \
  --within-summary "$EXP/analysis_development_clean_cv/summary.json" \
  --output-root "$EXP/analysis_crosssubject_dev"
touch "$EXP/CROSSSUBJECT_DEVELOPMENT_COMPLETE"
