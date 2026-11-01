#!/usr/bin/env bash
set -u

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926
V2=$ROOT/experiments/emotion_deap_v2_20260926
CODE=$EXP/code/run_emotion_deap_v2_deepconv_mix.py
BASE_DIR=$ROOT/experiments/emotion_deap_v1_20260926/code
BASE=$BASE_DIR
AUDIT=$BASE_DIR/audit_deap_readonly.py
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
mkdir -p "$EXP/logs"

python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit.json"

arms=(replace100 concat50 concat100)
subjects=(0 14 16 30)
pids=()
job=0
for arm in "${arms[@]}"; do
  for subject in "${subjects[@]}"; do
    gpu=$((job % 4))
    log="$EXP/logs/train_${arm}_sub${subject}.log"
    CUDA_VISIBLE_DEVICES=$gpu python3 "$CODE" \
      --stage train --source-root "$SOURCE" --experiment-root "$EXP" \
      --v2-root "$V2" --base-code "$BASE" --arm "$arm" \
      --subjects "$subject" --device cuda:0 >"$log" 2>&1 &
    pids+=("$!")
    job=$((job + 1))
    if (( ${#pids[@]} == 8 )); then
      status=0
      for pid in "${pids[@]}"; do wait "$pid" || status=1; done
      if (( status != 0 )); then exit 1; fi
      pids=()
    fi
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi

pids=()
for i in "${!subjects[@]}"; do
  subject=${subjects[$i]}
  log="$EXP/logs/eval_sub${subject}.log"
  CUDA_VISIBLE_DEVICES=$i python3 "$CODE" \
    --stage evaluate --source-root "$SOURCE" --experiment-root "$EXP" \
    --v2-root "$V2" --base-code "$BASE" --subjects "$subject" \
    --device cuda:0 >"$log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi

python3 "$CODE" --stage analyze --source-root "$SOURCE" \
  --experiment-root "$EXP" --v2-root "$V2" --base-code "$BASE" \
  --subjects "${subjects[@]}" --device cpu >"$EXP/logs/analyze.log" 2>&1
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after_dev.json"
cmp "$EXP/source_audit.json" "$EXP/source_audit_after_dev.json"
touch "$EXP/COMPLETE"
