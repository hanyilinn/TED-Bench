#!/usr/bin/env bash
set -euo pipefail
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
ALLOCATION=$EXP/code/emotion_faced_v1_usable_allocation_20260926.json
subjects=(sub-000 sub-001 sub-006 sub-041 sub-044 sub-051 sub-053 sub-055
          sub-057 sub-070 sub-071 sub-088 sub-089 sub-091 sub-093 sub-099
          sub-100 sub-108 sub-115 sub-119)
arms=(clean augmented)
families=(V_TS A_TS V_DC A_DC)
mkdir -p "$EXP/logs/late32_variant" "$EXP/logs/late32_fixed_epoch"
for attempt in {1..120}; do
  if [[ -e "$EXP/DEVELOPMENT_LATE32_CACHE_COMPLETE" ]]; then break; fi
  sleep 30
done
if [[ ! -e "$EXP/DEVELOPMENT_LATE32_CACHE_COMPLETE" || \
      ! -e "$EXP/FIXED_EPOCH_DEVELOPMENT_COMPLETE" ]]; then
  echo "Required development cache or early32 fixed-epoch results missing" >&2
  exit 1
fi
python3 "$EXP/code/audit_emotion_faced_v1_late32_alignment.py" \
  --early-root "$EXP/cache_development_canonical" \
  --late-root "$EXP/cache_development_late32" \
  --subjects "${subjects[@]}" \
  --output "$EXP/source_metadata/late32_alignment_audit.json"
pids=()
for sid in "${subjects[@]}"; do
  python3 "$EXP/code/prepare_emotion_faced_v1_train_variant.py" \
    --benchmark-root "$ROOT" \
    --cache "$EXP/cache_development_late32/$sid.npz" \
    --output-root "$EXP/variant_development_late32" --subject "$sid" \
    >"$EXP/logs/late32_variant/$sid.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == 4 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then exit 1; fi
    pids=()
  fi
done
pids=()
job=0
for arm in "${arms[@]}"; do
  for family in "${families[@]}"; do
    for sid in "${subjects[@]}"; do
      gpu=$((job % 4))
      PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$gpu python3 \
        "$EXP/code/run_emotion_faced_v1_fixed_epoch_dev.py" \
        --source-root "$SOURCE" \
        --cache-root "$EXP/cache_development_late32" \
        --variant-root "$EXP/variant_development_late32" \
        --development-allocation "$ALLOCATION" \
        --output-root "$EXP/models_fixed_epoch_late32" \
        --subject "$sid" --family "$family" --arm "$arm" --device cuda:0 \
        >"$EXP/logs/late32_fixed_epoch/${arm}_${family}_${sid}.log" 2>&1 &
      pids+=("$!")
      job=$((job+1))
      if (( ${#pids[@]} == 4 )); then
        status=0
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        if (( status != 0 )); then exit 1; fi
        pids=()
      fi
    done
  done
done
python3 "$EXP/code/analyze_emotion_faced_v1_late_window_dev.py" \
  --late-model-root "$EXP/models_fixed_epoch_late32" \
  --early-fixed-summary "$EXP/analysis_fixed_epoch_dev/summary.json" \
  --development-allocation "$ALLOCATION" \
  --late-cache-root "$EXP/cache_development_late32" \
  --alignment-audit "$EXP/source_metadata/late32_alignment_audit.json" \
  --output-root "$EXP/analysis_late32_dev"
touch "$EXP/LATE32_DEVELOPMENT_COMPLETE"
