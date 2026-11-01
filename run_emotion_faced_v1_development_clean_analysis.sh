#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
for attempt in {1..180}; do
  if [[ -e "$EXP/DEVELOPMENT_WITHIN_SUBJECT_TRAIN_COMPLETE" ]]; then break; fi
  sleep 30
done
if [[ ! -e "$EXP/DEVELOPMENT_WITHIN_SUBJECT_TRAIN_COMPLETE" ]]; then
  echo "FACED development decoder training did not complete within 90 minutes" >&2
  exit 1
fi
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 python3 \
  "$EXP/code/analyze_emotion_faced_v1_development_clean_cv.py" \
  --source-root /data2/ylhan2025/10_TSception-main/train_decode \
  --cache-root "$EXP/cache_development_canonical" \
  --pilot-model-root "$EXP/models_pilot_fold0" \
  --development-model-root "$EXP/models_development_within_subject" \
  --development-allocation "$EXP/code/emotion_faced_v1_usable_allocation_20260926.json" \
  --output-root "$EXP/analysis_development_clean_cv" --device cuda:0
touch "$EXP/DEVELOPMENT_CLEAN_ANALYSIS_COMPLETE"
