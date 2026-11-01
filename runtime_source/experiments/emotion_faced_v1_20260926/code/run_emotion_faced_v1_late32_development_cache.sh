#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
PY=$EXP/env_py311/bin/python
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
INDEX=$EXP/source_metadata/zarr_index.json
OUT=$EXP/cache_development_late32
mkdir -p "$OUT" "$EXP/logs/late32_cache"
subjects=(sub-000 sub-001 sub-006 sub-041 sub-044 sub-051 sub-053 sub-055
          sub-057 sub-070 sub-071 sub-088 sub-089 sub-091 sub-093 sub-099
          sub-100 sub-108 sub-115 sub-119)
process_one() {
  local sid=$1
  local metadata=$EXP/raw_development
  case "$sid" in
    sub-000|sub-001|sub-041|sub-100) metadata=$EXP/raw_pilot ;;
  esac
  if [[ -s "$OUT/$sid.npz" && -s "$OUT/$sid.json" ]]; then
    echo "[late32] skip existing $sid"
    return
  fi
  "$PY" "$EXP/code/preprocess_emotion_faced_v1_zarr_pilot.py" \
    --metadata-root "$metadata" --zarr-index "$INDEX" \
    --output-root "$OUT" --window late32 \
    --development-allocation "$ALLOCATION" --subjects "$sid"
}
pids=()
for sid in "${subjects[@]}"; do
  process_one "$sid" >"$EXP/logs/late32_cache/$sid.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == 4 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then exit 1; fi
    pids=()
  fi
done
touch "$EXP/DEVELOPMENT_LATE32_CACHE_COMPLETE"
