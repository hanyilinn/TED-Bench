#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
PY=$EXP/env_py311/bin/python
RUN=$EXP/code/preprocess_emotion_faced_v1_zarr_pilot.py
mkdir -p "$EXP/logs" "$EXP/cache_pilot_canonical"
test -f "$EXP/PILOT_METADATA_COMPLETE"
test -f "$EXP/ZARR_ENV_READY"
test -s "$EXP/code/emotion_faced_v1_montage_and_rate_amendment_20260926.json"

pids=()
for subject in sub-000 sub-001 sub-041 sub-100; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" "$RUN" \
    --metadata-root "$EXP/raw_pilot" \
    --zarr-index "$EXP/source_metadata/zarr_index.json" \
    --output-root "$EXP/cache_pilot_canonical" --subjects "$subject" \
    >"$EXP/logs/${subject}_canonical_preprocess.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if (( status != 0 )); then
  echo "At least one FACED canonical pilot preprocess worker failed" >&2
  exit 1
fi
touch "$EXP/PILOT_CANONICAL_CACHE_COMPLETE"
