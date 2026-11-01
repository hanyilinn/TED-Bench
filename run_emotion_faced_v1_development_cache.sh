#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
BASE=https://data.nemar.org/nm000112/v1.1.3
PY=$EXP/env_py311/bin/python
INDEX=$EXP/source_metadata/zarr_index.json
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
OUT=$EXP/cache_development_canonical
mkdir -p "$OUT" "$EXP/logs/development_cache"
subjects=(sub-006 sub-044 sub-051 sub-053 sub-055 sub-057 sub-070 sub-071
          sub-088 sub-089 sub-091 sub-093 sub-099 sub-108 sub-115 sub-119)
process_one() {
  local sid=$1
  local folder=$EXP/raw_development/$sid/eeg
  mkdir -p "$folder"
  local suffix name target
  for suffix in channels.tsv eeg.json events.json events.tsv; do
    name=${sid}_task-watchingVideoClips_${suffix}
    target=$folder/$name
    if [[ ! -s "$target" ]]; then
      curl -fLsS --retry 4 --retry-delay 5 \
        --output "$target.part" "$BASE/$sid/eeg/$name"
      mv "$target.part" "$target"
    fi
  done
  if [[ ! -s "$OUT/$sid.npz" ]]; then
    "$PY" "$EXP/code/preprocess_emotion_faced_v1_zarr_pilot.py" \
      --metadata-root "$EXP/raw_development" --zarr-index "$INDEX" \
      --output-root "$OUT" --development-allocation "$ALLOCATION" \
      --subjects "$sid"
  fi
}
pids=()
for sid in "${subjects[@]}"; do
  process_one "$sid" >"$EXP/logs/development_cache/$sid.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == 4 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then exit 1; fi
    pids=()
  fi
done
for sid in sub-000 sub-001 sub-041 sub-100; do
  for suffix in npz json; do
    if [[ ! -e "$OUT/$sid.$suffix" ]]; then
      ln -s "../cache_pilot_canonical/$sid.$suffix" "$OUT/$sid.$suffix"
    fi
  done
done
touch "$EXP/DEVELOPMENT_CACHE_COMPLETE"
