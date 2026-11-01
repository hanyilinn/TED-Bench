#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
PY=$EXP/env_py311/bin/python
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
INDEX=$EXP/source_metadata/zarr_index.json
subjects=(sub-000 sub-001 sub-041)
mkdir -p "$EXP/logs/raw32_technical_pilot" "$EXP/cache_raw32_technical_pilot"
pids=()
for sid in "${subjects[@]}"; do
  PYTHONDONTWRITEBYTECODE=1 "$PY" \
    "$EXP/code/extract_emotion_faced_v1_raw32_technical_pilot.py" \
    --metadata-root "$EXP/raw_pilot" \
    --zarr-index "$INDEX" \
    --late-cache-root "$EXP/cache_development_late32" \
    --development-allocation "$ALLOCATION" \
    --output-root "$EXP/cache_raw32_technical_pilot" --subject "$sid" \
    >"$EXP/logs/raw32_technical_pilot/$sid.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then
  echo 'Raw32 technical pilot extraction failed; inspect per-subject logs' >&2
  exit 1
fi
touch "$EXP/RAW32_TECHNICAL_PILOT_COMPLETE"
