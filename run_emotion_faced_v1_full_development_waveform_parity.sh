#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
PY="$EXP/env_py311/bin/python"
SCRIPT="$EXP/code/audit_emotion_faced_v1_full_development_waveform_parity.py"
ALLOCATION="$EXP/code/emotion_faced_v1_usable_allocation_20260926.json"
CACHE="$EXP/cache_filter_first_development"
OUT="$EXP/analysis_full_waveform_parity_20260927"
LOG="$EXP/logs/full_waveform_parity_20260927"
test -f "$EXP/FILTER_FIRST_DEVELOPMENT_CACHE_COMPLETE"
mkdir -p "$OUT" "$LOG"

subjects=(sub-000 sub-001 sub-006 sub-041 sub-044 sub-051 sub-053 sub-055
          sub-057 sub-070 sub-071 sub-088 sub-089 sub-091 sub-093 sub-099
          sub-100 sub-108 sub-115 sub-119)
pids=()
for sid in "${subjects[@]}"; do
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PY" "$SCRIPT" --allocation "$ALLOCATION" --cache-root "$CACHE" \
    --output "$OUT/$sid.json" --subject "$sid" >"$LOG/$sid.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == 4 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then
      echo 'Waveform parity batch failed; see per-subject logs' >&2
      exit 1
    fi
    pids=()
  fi
done
if (( ${#pids[@]} != 0 )); then
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if (( status != 0 )); then
    echo 'Waveform parity final batch failed; see per-subject logs' >&2
    exit 1
  fi
fi
PYTHONDONTWRITEBYTECODE=1 "$PY" \
  "$EXP/code/analyze_emotion_faced_v1_full_development_waveform_parity.py" \
  --allocation "$ALLOCATION" --row-root "$OUT" --output "$OUT/summary.json"
touch "$EXP/FULL_DEVELOPMENT_WAVEFORM_PARITY_COMPLETE"
