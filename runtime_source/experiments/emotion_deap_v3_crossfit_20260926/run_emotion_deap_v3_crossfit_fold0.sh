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
mkdir -p "$EXP/logs/fold0"
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_before_fold0.json"

noises=(EOG EMG ECG motion)
pids=()
for gpu in 0 1 2 3; do
  noise=${noises[$gpu]}
  CUDA_VISIBLE_DEVICES=$gpu python3 "$TRAIN" \
    --source-root "$SOURCE" --experiment-root "$EXP" --base-code "$BASE" \
    --fold 0 --train-subjects 9 13 17 21 25 29 \
    --validation-subjects 1 5 --heldout-subjects 0 14 16 30 \
    --noise-types "$noise" --device cuda:0 \
    >"$EXP/logs/fold0/train_${noise}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi

groups=("0" "14" "16" "30")
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu python3 "$EVAL" --stage evaluate \
    --source-root "$SOURCE" --experiment-root "$EXP" \
    --v2-root "$V2" --mix-root "$MIX" --gate-root "$GATE" \
    --base-code "$BASE" --v2-code "$V2_CODE" --mix-code "$MIX_CODE" \
    --gate-code "$GATE_CODE" --subjects ${groups[$gpu]} --device cuda:0 \
    --task-name fold0 --finetuned-root "$EXP/checkpoints" \
    >"$EXP/logs/fold0/eval_sub${groups[$gpu]}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi

python3 "$EVAL" --stage analyze --source-root "$SOURCE" \
  --experiment-root "$EXP" --v2-root "$V2" --mix-root "$MIX" \
  --gate-root "$GATE" --base-code "$BASE" --v2-code "$V2_CODE" \
  --mix-code "$MIX_CODE" --gate-code "$GATE_CODE" \
  --subjects 0 14 16 30 --device cpu --task-name fold0 \
  --finetuned-root "$EXP/checkpoints" >"$EXP/logs/fold0/analyze.log" 2>&1
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after_fold0.json"
cmp "$EXP/source_audit_before_fold0.json" "$EXP/source_audit_after_fold0.json"
touch "$EXP/FOLD0_COMPLETE"
