#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
CODE="$ROOT/code"
PY=python3
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
PLAN="$CODE/emotion_faced_v1_channel_norm_loso_threshold_plan_20260927.json"
ALLOC="$CODE/emotion_faced_v1_usable_allocation_20260926.json"
OUT="$ROOT/analysis_channel_norm_loso_threshold_dev_20260927"
mkdir -p "$OUT/logs" "$OUT/probabilities"
cd "$CODE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

declare -a pids=()
for family in V_TS A_TS V_DC A_DC; do
  "$PY" "$CODE/extract_emotion_faced_v1_channel_norm_probs.py" \
    --plan "$PLAN" --source-root "$SOURCE" \
    --cache-root "$ROOT/cache_filter_first_development" \
    --model-root "$ROOT/models_channel_fold_norm_dev_20260927" \
    --allocation "$ALLOC" --output-root "$OUT/probabilities" \
    --family "$family" >"$OUT/logs/$family.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if [[ "$failed" -ne 0 ]]; then
  echo "Probability extraction failed; inspect family logs" >&2
  exit 1
fi

"$PY" "$CODE/analyze_emotion_faced_v1_channel_norm_loso_threshold_dev.py" \
  --plan "$PLAN" --allocation "$ALLOC" \
  --extraction-root "$OUT/probabilities" \
  --channel-summary "$ROOT/analysis_channel_fold_norm_dev_20260927/final/summary.json" \
  --output-root "$OUT/final"
echo CHANNEL_NORM_LOSO_THRESHOLD_DEV_COMPLETE
