#!/usr/bin/env bash
set -u
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v3_confirmation_20260926
CF=$ROOT/experiments/emotion_deap_v3_crossfit_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
MIX=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926
GATE=$ROOT/experiments/emotion_deap_v2_method_gate_20260926
TRAIN_DEN=$EXP/code/train_emotion_deap_crossfit_denoiser.py
RUN=$EXP/code/run_emotion_deap_v3_confirmation.py
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
MIX_CODE=$MIX/code/run_emotion_deap_v2_deepconv_mix.py
GATE_CODE=$GATE/code/run_emotion_deap_v2_method_gate.py
ALPHA=$CF/analysis/summary.json
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py
subjects=(2 3 4 6 7 8 10 11 12 15 18 19 20 22 23 24 26 27 28 31)
families=(V_TS A_TS V_DC A_DC)
noises=(EOG EMG ECG motion)
mkdir -p "$EXP/logs/denoiser" "$EXP/logs/decoder" "$EXP/logs/eval"
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_before_confirmation.json"

den_pids=()
for gpu in 0 1 2 3; do
  noise=${noises[$gpu]}
  CUDA_VISIBLE_DEVICES=$gpu python3 "$TRAIN_DEN" \
    --source-root "$SOURCE" --experiment-root "$EXP" --base-code "$BASE" \
    --fold final12 --train-subjects 0 14 16 30 1 5 9 13 17 21 \
    --validation-subjects 25 29 --heldout-subjects "${subjects[@]}" \
    --noise-types "$noise" --device cuda:0 \
    >"$EXP/logs/denoiser/train_${noise}.log" 2>&1 &
  den_pids+=("$!")
done

pids=()
job=0
for family in "${families[@]}"; do
  for subject in "${subjects[@]}"; do
    gpu=$((job % 4))
    CUDA_VISIBLE_DEVICES=$gpu python3 "$RUN" --stage train \
      --source-root "$SOURCE" --experiment-root "$EXP" \
      --base-code "$BASE" --mix-code "$MIX_CODE" --gate-code "$GATE_CODE" \
      --alpha-summary "$ALPHA" --finetuned-root "$EXP/checkpoints" \
      --family "$family" --subjects "$subject" --device cuda:0 \
      >"$EXP/logs/decoder/train_${family}_sub${subject}.log" 2>&1 &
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
status=0
for pid in "${den_pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi

pids=()
job=0
for subject in "${subjects[@]}"; do
  gpu=$((job % 4))
  CUDA_VISIBLE_DEVICES=$gpu python3 "$RUN" --stage evaluate \
    --source-root "$SOURCE" --experiment-root "$EXP" \
    --base-code "$BASE" --mix-code "$MIX_CODE" --gate-code "$GATE_CODE" \
    --alpha-summary "$ALPHA" --finetuned-root "$EXP/checkpoints" \
    --task-name final12 --subjects "$subject" --device cuda:0 \
    >"$EXP/logs/eval/sub${subject}.log" 2>&1 &
  pids+=("$!")
  job=$((job + 1))
  if (( ${#pids[@]} == 8 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then exit 1; fi
    pids=()
  fi
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi

python3 "$RUN" --stage analyze --source-root "$SOURCE" \
  --experiment-root "$EXP" --base-code "$BASE" --mix-code "$MIX_CODE" \
  --gate-code "$GATE_CODE" --alpha-summary "$ALPHA" \
  --finetuned-root "$EXP/checkpoints" --subjects "${subjects[@]}" \
  --device cpu >"$EXP/logs/analyze.log" 2>&1
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after_confirmation.json"
cmp "$EXP/source_audit_before_confirmation.json" "$EXP/source_audit_after_confirmation.json"
touch "$EXP/CONFIRMATION_COMPLETE"
