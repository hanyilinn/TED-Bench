#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_faced_deap_transfer_v2_native30_20260927
FACED=$ROOT/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py
RUN=$EXP/code/run_emotion_faced_deap_transfer_v2_native30.py
PLAN=$EXP/code/emotion_faced_deap_transfer_v2_native30_pilot_plan_20260927.json
CACHE=$FACED/cache_filter_first_development
ALLOCATION=$FACED/code/emotion_faced_v1_usable_allocation_20260926.json
mkdir -p "$EXP/logs" "$EXP/analysis"
test -f "$EXP/smoke.json"
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_before.json" \
  >"$EXP/logs/source_audit_before.log" 2>&1
families=(V_TS A_TS V_DC A_DC)
pids=()
for gpu in 0 1 2 3; do
  family=${families[$gpu]}
  CUDA_VISIBLE_DEVICES=$gpu python3 "$RUN" --stage pretrain \
    --source-root "$SOURCE" --cache-root "$CACHE" --allocation "$ALLOCATION" \
    --base-code "$BASE" --plan "$PLAN" --output-root "$EXP" \
    --family "$family" --device cuda:0 \
    >"$EXP/logs/pretrain_${family}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then echo 'Native30 pretraining failed; inspect logs' >&2; exit 1; fi
subjects=(sub-000 sub-001 sub-041)
jobs=()
for family in "${families[@]}"; do
  for subject in "${subjects[@]}"; do jobs+=("$family $subject"); done
done
for offset in 0 4 8; do
  pids=()
  for gpu in 0 1 2 3; do
    read -r family subject <<< "${jobs[$((offset + gpu))]}"
    CUDA_VISIBLE_DEVICES=$gpu python3 "$RUN" --stage pilot \
      --source-root "$SOURCE" --cache-root "$CACHE" --allocation "$ALLOCATION" \
      --base-code "$BASE" --plan "$PLAN" --output-root "$EXP" \
      --family "$family" --subject "$subject" --device cuda:0 \
      >"$EXP/logs/pilot_${family}_${subject}.log" 2>&1 &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if (( status != 0 )); then echo 'Native30 pilot batch failed; inspect logs' >&2; exit 1; fi
done
python3 "$RUN" --stage analyze --source-root "$SOURCE" \
  --cache-root "$CACHE" --allocation "$ALLOCATION" --base-code "$BASE" \
  --plan "$PLAN" --output-root "$EXP" --device cpu \
  >"$EXP/logs/analyze.log" 2>&1
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after.json" \
  >"$EXP/logs/source_audit_after.log" 2>&1
cmp "$EXP/source_audit_before.json" "$EXP/source_audit_after.json"
touch "$EXP/COMPLETE"
