#!/usr/bin/env bash
set -euo pipefail
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
subjects=(sub-000 sub-001 sub-041)
families=(V_TS A_TS V_DC A_DC)
if [[ ! -e "$EXP/FIXED_EPOCH_DEVELOPMENT_COMPLETE" || \
      ! -e "$EXP/LATE32_DEVELOPMENT_COMPLETE" ]]; then
  echo 'Required completed development comparisons missing' >&2
  exit 1
fi
mkdir -p "$EXP/logs/transfer_pilot" "$EXP/models_transfer_pilot"
pids=()
job=0
for family in "${families[@]}"; do
  for sid in "${subjects[@]}"; do
    gpu=$((job % 4))
    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$gpu python3 \
      "$EXP/code/run_emotion_faced_v1_stimulus_disjoint_transfer.py" \
      --source-root "$SOURCE" \
      --cache-root "$EXP/cache_development_canonical" \
      --development-allocation "$ALLOCATION" \
      --output-root "$EXP/models_transfer_pilot" \
      --subject "$sid" --family "$family" --device cuda:0 \
      >"$EXP/logs/transfer_pilot/${family}_${sid}.log" 2>&1 &
    pids+=("$!")
    job=$((job+1))
    if (( ${#pids[@]} == 4 )); then
      status=0
      for pid in "${pids[@]}"; do wait "$pid" || status=1; done
      if (( status != 0 )); then
        echo "transfer pilot batch failed; inspect per-job logs" >&2
        exit 1
      fi
      pids=()
    fi
  done
done
python3 "$EXP/code/analyze_emotion_faced_v1_transfer_pilot.py" \
  --model-root "$EXP/models_transfer_pilot" \
  --fixed-summary "$EXP/analysis_fixed_epoch_dev/summary.json" \
  --output-root "$EXP/analysis_transfer_pilot"
touch "$EXP/TRANSFER_PILOT_COMPLETE"
