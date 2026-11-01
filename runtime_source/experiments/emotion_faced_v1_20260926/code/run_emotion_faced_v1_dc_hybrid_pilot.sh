#!/usr/bin/env bash
set -euo pipefail
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
subjects=(sub-000 sub-001 sub-041)
families=(V_DC A_DC)
gpus=(0 1 3)
if [[ ! -e "$EXP/TRIAL_LEVEL_PILOT_COMPLETE" || \
      ! -e "$EXP/TS_TRIAL_LOSS_REPLICATION_COMPLETE" ]]; then
  echo 'Required prior development diagnostics missing' >&2
  exit 1
fi
mkdir -p "$EXP/logs/dc_hybrid_pilot" "$EXP/models_dc_hybrid_pilot"
pids=()
job=0
for family in "${families[@]}"; do
  for sid in "${subjects[@]}"; do
    gpu=${gpus[$((job % 3))]}
    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$gpu python3 \
      "$EXP/code/run_emotion_faced_v1_trial_level_loss.py" \
      --scope dc_hybrid_pilot \
      --source-root "$SOURCE" \
      --cache-root "$EXP/cache_development_canonical" \
      --development-allocation "$ALLOCATION" \
      --output-root "$EXP/models_dc_hybrid_pilot" \
      --subject "$sid" --family "$family" --device cuda:0 \
      >"$EXP/logs/dc_hybrid_pilot/${family}_${sid}.log" 2>&1 &
    pids+=("$!")
    job=$((job+1))
    if (( ${#pids[@]} == 3 )); then
      status=0
      for pid in "${pids[@]}"; do wait "$pid" || status=1; done
      if (( status != 0 )); then
        echo 'DC hybrid pilot batch failed; inspect per-job logs' >&2
        exit 1
      fi
      pids=()
    fi
  done
done
python3 "$EXP/code/analyze_emotion_faced_v1_dc_hybrid_pilot.py" \
  --model-root "$EXP/models_dc_hybrid_pilot" \
  --fixed-summary "$EXP/analysis_fixed_epoch_dev/summary.json" \
  --output-root "$EXP/analysis_dc_hybrid_pilot"
touch "$EXP/DC_HYBRID_PILOT_COMPLETE"
