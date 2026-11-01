#!/usr/bin/env bash
set -u
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v2_a_matched_concat_20260926
V2=$ROOT/experiments/emotion_deap_v2_20260926
MIX=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
RUN=$EXP/code/run_emotion_deap_v2_a_matched_concat.py
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
MIX_CODE=$MIX/code/run_emotion_deap_v2_deepconv_mix.py
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py
mkdir -p "$EXP/logs"
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit.json"

denoisers=(EEGDnet EEGIFNet SimpleCNN)
subjects=(0 14 16 30)
pids=()
job=0
for denoiser in "${denoisers[@]}"; do
  for subject in "${subjects[@]}"; do
    gpu=$((job % 4))
    CUDA_VISIBLE_DEVICES=$gpu python3 "$RUN" --stage train \
      --source-root "$SOURCE" --experiment-root "$EXP" --v2-root "$V2" \
      --mix-root "$MIX" --base-code "$BASE" --mix-code "$MIX_CODE" \
      --denoiser "$denoiser" --subjects "$subject" --device cuda:0 \
      >"$EXP/logs/train_${denoiser}_sub${subject}.log" 2>&1 &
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
