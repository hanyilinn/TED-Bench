#!/usr/bin/env bash
set -u
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v3_crossfit_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
V2=$ROOT/experiments/emotion_deap_v2_20260926
MIX=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926
GATE=$ROOT/experiments/emotion_deap_v2_method_gate_20260926
TRAIN=$EXP/code/train_emotion_deap_crossfit_denoiser.py
EVAL=$EXP/code/run_emotion_deap_v2_seedft_transfer.py
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
V2_CODE=$V2/code/run_emotion_deap_v2.py
MIX_CODE=$MIX/code/run_emotion_deap_v2_deepconv_mix.py
GATE_CODE=$GATE/code/run_emotion_deap_v2_method_gate.py
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py
mkdir -p "$EXP/logs/folds12"
cp "$EXP/analysis/REPORT.md" "$EXP/analysis/FOLD0_REPORT.md"
cp "$EXP/analysis/summary.json" "$EXP/analysis/fold0_summary.json"
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_before_folds12.json"

noises=(EOG EMG ECG motion)
pids=()
job=0
for fold in 1 2; do
  for noise in "${noises[@]}"; do
    gpu=$((job % 4))
    if (( fold == 1 )); then
      train_subjects="16 30 17 21 25 29"
      validation_subjects="0 14"
      heldout_subjects="1 5 9 13"
    else
      train_subjects="16 30 1 5 9 13"
      validation_subjects="0 14"
      heldout_subjects="17 21 25 29"
    fi
    CUDA_VISIBLE_DEVICES=$gpu python3 "$TRAIN" \
      --source-root "$SOURCE" --experiment-root "$EXP" --base-code "$BASE" \
      --fold "$fold" --train-subjects $train_subjects \
      --validation-subjects $validation_subjects \
      --heldout-subjects $heldout_subjects --noise-types "$noise" \
      --device cuda:0 >"$EXP/logs/folds12/train_fold${fold}_${noise}.log" 2>&1 &
    pids+=("$!")
    job=$((job + 1))
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi

subjects=(1 5 9 13 17 21 25 29)
pids=()
for i in "${!subjects[@]}"; do
  subject=${subjects[$i]}
  gpu=$((i % 4))
  if (( i < 4 )); then fold=1; else fold=2; fi
  CUDA_VISIBLE_DEVICES=$gpu python3 "$EVAL" --stage evaluate \
    --source-root "$SOURCE" --experiment-root "$EXP" \
    --v2-root "$V2" --mix-root "$MIX" --gate-root "$GATE" \
    --base-code "$BASE" --v2-code "$V2_CODE" --mix-code "$MIX_CODE" \
    --gate-code "$GATE_CODE" --subjects "$subject" --device cuda:0 \
    --task-name "fold${fold}" --finetuned-root "$EXP/checkpoints" \
    >"$EXP/logs/folds12/eval_sub${subject}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi

python3 "$EVAL" --stage analyze --source-root "$SOURCE" \
  --experiment-root "$EXP" --v2-root "$V2" --mix-root "$MIX" \
  --gate-root "$GATE" --base-code "$BASE" --v2-code "$V2_CODE" \
  --mix-code "$MIX_CODE" --gate-code "$GATE_CODE" \
  --subjects 0 14 16 30 1 5 9 13 17 21 25 29 --device cpu \
  --finetuned-root "$EXP/checkpoints" >"$EXP/logs/folds12/analyze.log" 2>&1
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after_folds12.json"
cmp "$EXP/source_audit_before_folds12.json" "$EXP/source_audit_after_folds12.json"
touch "$EXP/CROSSFIT12_COMPLETE"
