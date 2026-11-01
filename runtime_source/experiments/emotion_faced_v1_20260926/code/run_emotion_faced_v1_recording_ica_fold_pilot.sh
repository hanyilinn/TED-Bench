#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
test -f "$EXP/RECORDING_ICA_TECHNICAL_COMPLETE"
mkdir -p "$EXP/logs/recording_ica_fold_pilot" "$EXP/cache_recording_ica_fold_pilot"
pids=()
for sid in sub-000 sub-001 sub-041; do
  for endpoint in V A; do
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      python3 "$EXP/code/preprocess_emotion_faced_v1_recording_ica_fold_pilot.py" \
      --raw32-root "$EXP/cache_raw32_technical_pilot" \
      --late32-root "$EXP/cache_development_late32" \
      --allocation "$EXP/code/emotion_faced_v1_usable_allocation_20260926.json" \
      --output-root "$EXP/cache_recording_ica_fold_pilot" \
      --subject "$sid" --endpoint "$endpoint" \
      >"$EXP/logs/recording_ica_fold_pilot/${sid}_${endpoint}.log" 2>&1 &
    pids+=("$!")
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then
  echo 'Fold-wise ICA quality gate failed; no classifier should run' >&2
  exit 1
fi
test "$(find "$EXP/cache_recording_ica_fold_pilot" -name 'fold?.json' -type f | wc -l)" -eq 24
touch "$EXP/RECORDING_ICA_FOLDS_COMPLETE"
