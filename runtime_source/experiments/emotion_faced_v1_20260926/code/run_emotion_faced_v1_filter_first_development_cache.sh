#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
PY=$EXP/env_py311/bin/python
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
INDEX=$EXP/source_metadata/zarr_index.json
OUT=$EXP/cache_filter_first_development
test -f "$EXP/DEVELOPMENT_LATE32_CACHE_COMPLETE"
mkdir -p "$OUT" "$EXP/logs/filter_first_development_cache"
subjects=(sub-000 sub-001 sub-006 sub-041 sub-044 sub-051 sub-053 sub-055
          sub-057 sub-070 sub-071 sub-088 sub-089 sub-091 sub-093 sub-099
          sub-100 sub-108 sub-115 sub-119)
pids=()
for sid in "${subjects[@]}"; do
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PY" "$EXP/code/preprocess_emotion_faced_v1_filter_first_development.py" \
    --pilot-metadata-root "$EXP/raw_pilot" \
    --development-metadata-root "$EXP/raw_development" \
    --zarr-index "$INDEX" --allocation "$ALLOCATION" \
    --parent-root "$EXP/cache_development_late32" --output-root "$OUT" \
    --subject "$sid" \
    >"$EXP/logs/filter_first_development_cache/$sid.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == 4 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then
      echo 'Filter-first cache failed; inspect per-subject logs' >&2
      exit 1
    fi
    pids=()
  fi
done
PYTHONDONTWRITEBYTECODE=1 python3 \
  "$EXP/code/analyze_emotion_faced_v1_filter_first_quality.py" \
  --allocation "$ALLOCATION" --cache-root "$OUT" \
  --output-root "$EXP/analysis_filter_first_quality"
touch "$EXP/FILTER_FIRST_DEVELOPMENT_CACHE_COMPLETE"
