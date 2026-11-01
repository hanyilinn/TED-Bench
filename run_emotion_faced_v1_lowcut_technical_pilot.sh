#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
PY=$EXP/env_py311/bin/python
test -f "$EXP/FILTER_FIRST_DEVELOPMENT_CACHE_COMPLETE"
mkdir -p "$EXP/cache_lowcut_pilot" "$EXP/logs/lowcut_pilot"
pids=()
for sid in sub-000 sub-001 sub-041; do
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PY" "$EXP/code/preprocess_emotion_faced_v1_lowcut_pilot.py" \
    --pilot-metadata-root "$EXP/raw_pilot" \
    --zarr-index "$EXP/source_metadata/zarr_index.json" \
    --allocation "$EXP/code/emotion_faced_v1_usable_allocation_20260926.json" \
    --corrected-root "$EXP/cache_filter_first_development" \
    --output-root "$EXP/cache_lowcut_pilot" --subject "$sid" \
    >"$EXP/logs/lowcut_pilot/${sid}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then
  echo 'Low-cut technical pilot failed; inspect per-subject logs and manifests' >&2
  exit 1
fi
touch "$EXP/LOWCUT_TECHNICAL_PILOT_COMPLETE"
