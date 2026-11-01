#!/usr/bin/env bash
set -u
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v2_method_gate_20260926
MIX=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
RUN=$EXP/code/run_emotion_deap_v2_method_gate.py
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
MIX_CODE=$MIX/code/run_emotion_deap_v2_deepconv_mix.py
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py
mkdir -p "$EXP/logs"
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit.json"

families=(V_TS A_TS V_DC A_DC)
subjects=(1 5 9 13 17 21 25 29)
pids=()
job=0
for family in "${families[@]}"; do
  for subject in "${subjects[@]}"; do
    gpu=$((job % 4))
    CUDA_VISIBLE_DEVICES=$gpu python3 "$RUN" --stage train \
      --source-root "$SOURCE" --experiment-root "$EXP" \
      --base-code "$BASE" --mix-code "$MIX_CODE" --family "$family" \
      --subjects "$subject" --device cuda:0 \
      >"$EXP/logs/train_${family}_sub${subject}.log" 2>&1 &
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
  gpu=$((i % 4))
  CUDA_VISIBLE_DEVICES=$gpu python3 "$RUN" --stage evaluate \
    --source-root "$SOURCE" --experiment-root "$EXP" \
    --base-code "$BASE" --mix-code "$MIX_CODE" --subjects "$subject" \
    --device cuda:0 >"$EXP/logs/eval_sub${subject}.log" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == 4 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then exit 1; fi
    pids=()
  fi
done

python3 "$RUN" --stage analyze --source-root "$SOURCE" \
  --experiment-root "$EXP" --base-code "$BASE" --mix-code "$MIX_CODE" \
  --subjects "${subjects[@]}" --device cpu >"$EXP/logs/analyze.log" 2>&1
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after_method_gate.json"
cmp "$EXP/source_audit.json" "$EXP/source_audit_after_method_gate.json"
touch "$EXP/COMPLETE"
