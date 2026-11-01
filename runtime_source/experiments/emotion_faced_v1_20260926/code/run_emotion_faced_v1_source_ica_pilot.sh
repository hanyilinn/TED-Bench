#!/usr/bin/env bash
set -euo pipefail
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
subjects=(sub-000 sub-001 sub-041)
families=(V_TS A_TS V_DC A_DC)
if [[ ! -e "$EXP/LATE32_DEVELOPMENT_COMPLETE" ]]; then
  echo 'Required late32 development comparison missing' >&2
  exit 1
fi
mkdir -p "$EXP/logs/source_ica_preprocess" "$EXP/logs/source_ica_models"
pids=()
for sid in "${subjects[@]}"; do
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python3 "$EXP/code/preprocess_emotion_faced_v1_source_ica_pilot.py" \
      --late-cache-root "$EXP/cache_development_late32" \
      --development-allocation "$ALLOCATION" \
      --output-root "$EXP/cache_source_ica_pilot" --subject "$sid" \
      >"$EXP/logs/source_ica_preprocess/$sid.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then
  echo 'ICA preprocessing failed; inspect per-subject logs' >&2
  exit 1
fi
pids=()
job=0
for family in "${families[@]}"; do
  for sid in "${subjects[@]}"; do
    gpu=$((job % 4))
    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$gpu python3 \
      "$EXP/code/run_emotion_faced_v1_fixed_epoch_dev.py" \
      --source-root "$SOURCE" \
      --cache-root "$EXP/cache_source_ica_pilot" \
      --variant-root "$EXP/variant_development_late32" \
      --development-allocation "$ALLOCATION" \
      --output-root "$EXP/models_source_ica_pilot" \
      --subject "$sid" --family "$family" --arm clean --device cuda:0 \
      >"$EXP/logs/source_ica_models/${family}_${sid}.log" 2>&1 &
    pids+=("$!")
    job=$((job+1))
    if (( ${#pids[@]} == 4 )); then
      status=0
      for pid in "${pids[@]}"; do wait "$pid" || status=1; done
      if (( status != 0 )); then
        echo 'ICA decoder batch failed; inspect per-job logs' >&2
        exit 1
      fi
      pids=()
    fi
  done
done
python3 "$EXP/code/analyze_emotion_faced_v1_source_ica_pilot.py" \
  --ica-cache-root "$EXP/cache_source_ica_pilot" \
  --late-cache-root "$EXP/cache_development_late32" \
  --ica-model-root "$EXP/models_source_ica_pilot" \
  --late-model-root "$EXP/models_fixed_epoch_late32" \
  --output-root "$EXP/analysis_source_ica_pilot"
touch "$EXP/SOURCE_ICA_PILOT_COMPLETE"
