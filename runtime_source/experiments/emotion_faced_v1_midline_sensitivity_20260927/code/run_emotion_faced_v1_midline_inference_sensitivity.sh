#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
FACED=$ROOT/experiments/emotion_faced_v1_20260926
EXP=$ROOT/experiments/emotion_faced_v1_midline_sensitivity_20260927
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
RUN=$EXP/code/run_emotion_faced_v1_midline_inference_sensitivity.py
PLAN=$EXP/code/emotion_faced_v1_midline_inference_sensitivity_plan_20260927.json
CACHE=$FACED/cache_filter_first_development
MODELS=$FACED/models_corrected_transfer_dev_20260927
ALLOCATION=$FACED/code/emotion_faced_v1_usable_allocation_20260926.json
DECODER=$FACED/code/run_emotion_faced_v1_decoder_pilot.py
mkdir -p "$EXP/logs" "$EXP/outputs"
families=(V_TS A_TS V_DC A_DC)
subjects=(sub-000 sub-001 sub-041)
jobs=()
for family in "${families[@]}"; do
  for subject in "${subjects[@]}"; do jobs+=("$family $subject"); done
done
for offset in 0 4 8; do
  pids=()
  for gpu in 0 1 2 3; do
    read -r family subject <<< "${jobs[$((offset + gpu))]}"
    CUDA_VISIBLE_DEVICES=$gpu python3 "$RUN" --stage subject \
      --source-root "$SOURCE" --cache-root "$CACHE" --model-root "$MODELS" \
      --allocation "$ALLOCATION" --decoder-code "$DECODER" --plan "$PLAN" \
      --output-root "$EXP/outputs" --family "$family" --subject "$subject" \
      --device cuda:0 >"$EXP/logs/${family}_${subject}.log" 2>&1 &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if (( status != 0 )); then echo 'Midline sensitivity batch failed' >&2; exit 1; fi
done
python3 "$RUN" --stage analyze --source-root "$SOURCE" \
  --cache-root "$CACHE" --model-root "$MODELS" --allocation "$ALLOCATION" \
  --decoder-code "$DECODER" --plan "$PLAN" --output-root "$EXP/outputs" \
  --device cpu >"$EXP/logs/analyze.log" 2>&1
touch "$EXP/COMPLETE"
