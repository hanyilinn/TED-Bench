#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION="$EXP/code/emotion_faced_v1_usable_allocation_20260926.json"
AMENDMENT="$EXP/code/emotion_faced_v1_spectral_teacher_dev_amendment_20260927.json"
MODEL_ROOT="$EXP/models_spectral_teacher_dev_20260927"
BASELINE_ROOT="$EXP/models_epoch_curve_dev_20260927"
ANALYSIS_ROOT="$EXP/analysis_spectral_teacher_dev_20260927"
LOG_ROOT="$EXP/logs/spectral_teacher_dev_20260927"
mkdir -p "$LOG_ROOT"

if [[ "${1:-}" != "--worker" ]]; then
  nohup bash "$0" --worker >"$LOG_ROOT/orchestrator.log" 2>&1 </dev/null &
  echo "launched PID $!; log $LOG_ROOT/orchestrator.log"
  exit 0
fi

trap 'touch "$ANALYSIS_ROOT/FAILED"' ERR
test -f "$EXP/EPOCH_CURVE_DEV_COMPLETE"
test -f "$EXP/FILTER_FIRST_DEVELOPMENT_CACHE_COMPLETE"
test -d "$SOURCE"
test -f "$ALLOCATION"
test -f "$AMENDMENT"
test -f "$EXP/code/run_emotion_faced_v1_spectral_teacher_dev.py"
mkdir -p "$MODEL_ROOT" "$ANALYSIS_ROOT"
sha256sum "$SOURCE/networks.py" "$SOURCE/baselines.py" >"$ANALYSIS_ROOT/source_code_before.sha256"

PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 "$EXP/code/test_emotion_faced_v1_spectral_teacher.py"
mapfile -t jobs < <(PYTHONDONTWRITEBYTECODE=1 python3 \
  "$EXP/code/schedule_emotion_faced_v1_spectral_teacher_dev.py" \
  --allocation "$ALLOCATION" --amendment "$AMENDMENT" \
  --output "$ANALYSIS_ROOT/schedule.json")
if (( ${#jobs[@]} != 80 )); then
  echo "Unexpected spectral-teacher schedule length ${#jobs[@]}" >&2
  exit 1
fi

pids=()
for entry in "${jobs[@]}"; do
  read -r sid family gpu <<< "$entry"
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    CUDA_VISIBLE_DEVICES="$gpu" python3 \
    "$EXP/code/run_emotion_faced_v1_spectral_teacher_dev.py" \
    --source-root "$SOURCE" \
    --cache-root "$EXP/cache_filter_first_development" \
    --allocation "$ALLOCATION" --amendment "$AMENDMENT" \
    --output-root "$MODEL_ROOT" --subject "$sid" --family "$family" \
    --device cuda:0 >"$LOG_ROOT/${family}_${sid}.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == 4 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then
      echo 'Spectral-teacher batch failed; inspect per-subject logs and partial checkpoints' >&2
      exit 1
    fi
    pids=()
  fi
done

PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 "$EXP/code/analyze_emotion_faced_v1_spectral_teacher_dev.py" \
  --model-root "$MODEL_ROOT" --baseline-root "$BASELINE_ROOT" \
  --allocation "$ALLOCATION" --amendment "$AMENDMENT" \
  --schedule "$ANALYSIS_ROOT/schedule.json" --output-root "$ANALYSIS_ROOT/final"
sha256sum "$SOURCE/networks.py" "$SOURCE/baselines.py" >"$ANALYSIS_ROOT/source_code_after.sha256"
cmp "$ANALYSIS_ROOT/source_code_before.sha256" "$ANALYSIS_ROOT/source_code_after.sha256"
touch "$ANALYSIS_ROOT/COMPLETE"
echo 'FACED spectral-teacher development screen complete'
