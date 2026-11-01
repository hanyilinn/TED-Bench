#!/usr/bin/env bash
set -euo pipefail
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
subjects=(sub-006 sub-044 sub-051 sub-053 sub-055 sub-057 sub-070 sub-071
          sub-088 sub-089 sub-091 sub-093 sub-099 sub-108 sub-115 sub-119)
families=(V_TS A_TS V_DC A_DC)
mkdir -p "$EXP/logs/development_variant" "$EXP/logs/development_decoder"
for attempt in {1..90}; do
  if [[ -e "$EXP/DEVELOPMENT_CACHE_COMPLETE" ]]; then break; fi
  sleep 20
done
if [[ ! -e "$EXP/DEVELOPMENT_CACHE_COMPLETE" ]]; then
  echo "Development cache did not complete within 30 minutes" >&2
  exit 1
fi
pids=()
for sid in "${subjects[@]}"; do
  python3 "$EXP/code/prepare_emotion_faced_v1_train_variant.py" \
    --benchmark-root "$ROOT" --cache "$EXP/cache_development_canonical/$sid.npz" \
    --output-root "$EXP/variant_development_canonical" --subject "$sid" \
    >"$EXP/logs/development_variant/$sid.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == 4 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then exit 1; fi
    pids=()
  fi
done
touch "$EXP/DEVELOPMENT_VARIANT_COMPLETE"
pids=()
job=0
for sid in "${subjects[@]}"; do
  for family in "${families[@]}"; do
    for fold in 0 1 2 3; do
      gpu=$((job % 4))
      PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$gpu python3 \
        "$EXP/code/run_emotion_faced_v1_decoder_pilot.py" \
        --source-root "$SOURCE" \
        --cache-root "$EXP/cache_development_canonical" \
        --variant-root "$EXP/variant_development_canonical" \
        --output-root "$EXP/models_development_within_subject" \
        --development-allocation "$ALLOCATION" \
        --subject "$sid" --family "$family" --fold "$fold" --device cuda:0 \
        >"$EXP/logs/development_decoder/${sid}_${family}_fold${fold}.log" 2>&1 &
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
touch "$EXP/DEVELOPMENT_WITHIN_SUBJECT_TRAIN_COMPLETE"
