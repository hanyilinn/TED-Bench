#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
CODE="$EXP/code"
ALLOCATION="$CODE/emotion_faced_v1_usable_allocation_20260926.json"
AMENDMENT="$CODE/emotion_faced_v1_trial_mixup_pilot_amendment_20260927.json"
MODEL_ROOT="$EXP/models_trial_mixup_pilot_20260927"
BASELINE_ROOT="$EXP/models_epoch_curve_dev_20260927"
ANALYSIS_ROOT="$EXP/analysis_trial_mixup_pilot_20260927"
LOG_ROOT="$EXP/logs/trial_mixup_pilot_20260927"
mkdir -p "$LOG_ROOT"

if [[ "${1:-}" != "--worker" ]]; then
  nohup bash "$0" --worker >"$LOG_ROOT/orchestrator.log" 2>&1 </dev/null &
  echo "launched PID $!; log $LOG_ROOT/orchestrator.log"
  exit 0
fi

trap 'touch "$ANALYSIS_ROOT/FAILED"' ERR
test -f "$EXP/FILTER_FIRST_DEVELOPMENT_CACHE_COMPLETE"
test -f "$EXP/EPOCH_CURVE_DEV_COMPLETE"
test -f "$AMENDMENT"
test -d "$BASELINE_ROOT"
mkdir -p "$MODEL_ROOT" "$ANALYSIS_ROOT"
sha256sum "$SOURCE/networks.py" "$SOURCE/baselines.py" >"$ANALYSIS_ROOT/source_code_before.sha256"
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 "$CODE/test_emotion_faced_v1_trial_mixup_pilot.py"

subjects=(sub-000 sub-001 sub-041)
families=(V_TS A_TS V_DC A_DC)
for sid in "${subjects[@]}"; do
  pids=()
  for gpu in 0 1 2 3; do
    family="${families[$gpu]}"
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      CUDA_VISIBLE_DEVICES="$gpu" python3 "$CODE/run_emotion_faced_v1_trial_mixup_pilot.py" \
      --source-root "$SOURCE" --cache-root "$EXP/cache_filter_first_development" \
      --allocation "$ALLOCATION" --amendment "$AMENDMENT" \
      --output-root "$MODEL_ROOT" --subject "$sid" --family "$family" \
      --device cuda:0 >"$LOG_ROOT/${family}_${sid}.log" 2>&1 &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if (( status != 0 )); then
    echo "Trial-mixup pilot batch failed for $sid" >&2
    exit 1
  fi
done

PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 "$CODE/analyze_emotion_faced_v1_trial_mixup_pilot.py" \
  --candidate-root "$MODEL_ROOT" --baseline-root "$BASELINE_ROOT" \
  --amendment "$AMENDMENT" --output-root "$ANALYSIS_ROOT/final"
sha256sum "$SOURCE/networks.py" "$SOURCE/baselines.py" >"$ANALYSIS_ROOT/source_code_after.sha256"
cmp "$ANALYSIS_ROOT/source_code_before.sha256" "$ANALYSIS_ROOT/source_code_after.sha256"
touch "$ANALYSIS_ROOT/COMPLETE"
echo "FACED trial-mixup pilot complete"
