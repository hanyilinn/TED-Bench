#!/usr/bin/env bash
set -u
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v2_a_ensemble_20260926
V2=$ROOT/experiments/emotion_deap_v2_20260926
MIX=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
RUN=$EXP/code/run_emotion_deap_v2_a_ensemble.py
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
MIX_CODE=$MIX/code/run_emotion_deap_v2_deepconv_mix.py
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py
mkdir -p "$EXP/logs"
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit.json"

pids=()
job=0
for member in 1 2; do
  for subject in 0 14 16 30; do
    gpu=$((job % 4))
    CUDA_VISIBLE_DEVICES=$gpu python3 "$RUN" --stage train \
      --source-root "$SOURCE" --experiment-root "$EXP" --v2-root "$V2" \
      --mix-root "$MIX" --base-code "$BASE" --mix-code "$MIX_CODE" \
      --member "$member" --subjects "$subject" --device cuda:0 \
      >"$EXP/logs/train_member${member}_sub${subject}.log" 2>&1 &
    pids+=("$!")
    job=$((job + 1))
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi

pids=()
subjects=(0 14 16 30)
for i in "${!subjects[@]}"; do
  subject=${subjects[$i]}
  CUDA_VISIBLE_DEVICES=$i python3 "$RUN" --stage evaluate \
    --source-root "$SOURCE" --experiment-root "$EXP" --v2-root "$V2" \
    --mix-root "$MIX" --base-code "$BASE" --mix-code "$MIX_CODE" \
    --subjects "$subject" --device cuda:0 \
    >"$EXP/logs/eval_sub${subject}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi

python3 "$RUN" --stage analyze --source-root "$SOURCE" \
  --experiment-root "$EXP" --v2-root "$V2" --mix-root "$MIX" \
  --base-code "$BASE" --mix-code "$MIX_CODE" --subjects 0 14 16 30 \
  --device cpu >"$EXP/logs/analyze.log" 2>&1
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after_dev.json"
cmp "$EXP/source_audit.json" "$EXP/source_audit_after_dev.json"
touch "$EXP/COMPLETE"
