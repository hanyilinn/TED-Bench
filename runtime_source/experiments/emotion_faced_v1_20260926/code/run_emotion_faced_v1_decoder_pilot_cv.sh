#!/usr/bin/env bash
set -euo pipefail
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_faced_v1_20260926
SRC=/data2/ylhan2025/10_TSception-main/train_decode
mkdir -p "$EXP/logs/decoder_pilot_cv"
subjects=(sub-000 sub-001 sub-041)
families=(V_TS A_TS V_DC A_DC)
pids=()
job=0
for subject in "${subjects[@]}"; do
  for family in "${families[@]}"; do
    for fold in 1 2 3; do
      gpu=$((job % 4))
      PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$gpu python3 \
        "$EXP/code/run_emotion_faced_v1_decoder_pilot.py" \
        --source-root "$SRC" \
        --cache-root "$EXP/cache_pilot_canonical" \
        --variant-root "$EXP/variant_pilot_canonical" \
        --output-root "$EXP/models_pilot_fold0" \
        --subject "$subject" --family "$family" --fold "$fold" --device cuda:0 \
        >"$EXP/logs/decoder_pilot_cv/${subject}_${family}_fold${fold}.log" 2>&1 &
      pids+=("$!")
      job=$((job+1))
      if (( ${#pids[@]} == 8 )); then
        status=0
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        if (( status != 0 )); then exit 1; fi
        pids=()
      fi
    done
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi
touch "$EXP/PILOT_DECODER_CV_COMPLETE"
