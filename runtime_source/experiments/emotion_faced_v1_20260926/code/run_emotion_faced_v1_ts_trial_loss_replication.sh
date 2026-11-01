#!/usr/bin/env bash
set -euo pipefail
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
subjects=(sub-000 sub-001 sub-006 sub-041 sub-044 sub-051 sub-053 sub-055
          sub-057 sub-070 sub-071 sub-088 sub-089 sub-091 sub-093 sub-099
          sub-100 sub-108 sub-115 sub-119)
families=(V_TS A_TS)
if [[ ! -e "$EXP/TRIAL_LEVEL_PILOT_COMPLETE" ]]; then
  echo 'Required completed trial-level pilot missing' >&2
  exit 1
fi
mkdir -p "$EXP/logs/ts_trial_loss_replication" "$EXP/models_ts_trial_loss_replication"
pids=()
job=0
for family in "${families[@]}"; do
  for sid in "${subjects[@]}"; do
    gpu=$((job % 4))
    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$gpu python3 \
      "$EXP/code/run_emotion_faced_v1_trial_level_loss.py" \
      --scope ts_full_development \
      --source-root "$SOURCE" \
      --cache-root "$EXP/cache_development_canonical" \
      --development-allocation "$ALLOCATION" \
      --output-root "$EXP/models_ts_trial_loss_replication" \
      --subject "$sid" --family "$family" --device cuda:0 \
      >"$EXP/logs/ts_trial_loss_replication/${family}_${sid}.log" 2>&1 &
    pids+=("$!")
    job=$((job+1))
    if (( ${#pids[@]} == 4 )); then
      status=0
      for pid in "${pids[@]}"; do wait "$pid" || status=1; done
      if (( status != 0 )); then
        echo 'TS replication batch failed; inspect per-job logs' >&2
        exit 1
      fi
      pids=()
    fi
  done
done
python3 "$EXP/code/analyze_emotion_faced_v1_ts_trial_loss_replication.py" \
  --model-root "$EXP/models_ts_trial_loss_replication" \
  --fixed-summary "$EXP/analysis_fixed_epoch_dev/summary.json" \
  --development-allocation "$ALLOCATION" \
  --output-root "$EXP/analysis_ts_trial_loss_replication"
touch "$EXP/TS_TRIAL_LOSS_REPLICATION_COMPLETE"
