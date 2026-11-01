#!/usr/bin/env bash
set -euo pipefail
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_rescnn_ct_exploratory_20260927
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
TRAIN=$EXP/code/run_emotion_deap_rescnn_ct_finetune.py
mkdir -p "$EXP/logs/train"
subjects=(2 3 4 6 7 8 10 11 12 15 18 19 20 22 23 24 26 27 28 31)
noises=(EOG EMG ECG motion)
models=(ResCNN CT_DCENet)
pids=()
for gpu in 0 1 2 3; do
  noise=${noises[$gpu]}
  (
    for model in "${models[@]}"; do
      CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python3 "$TRAIN" --source-root "$SOURCE" \
        --experiment-root "$EXP" --base-code "$BASE" \
        --fold final12 --train-subjects 0 14 16 30 1 5 9 13 17 21 \
        --validation-subjects 25 29 --heldout-subjects "${subjects[@]}" \
        --models "$model" --noise-types "$noise" --epochs 8 \
        --lr 5e-6 --batch-size 16 --lam-band 0.2 --lam-id 5.0 \
        --lam-diff 0.1 --device cuda:0 \
        >"$EXP/logs/train/${noise}_${model}.log" 2>&1
    done
  ) &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then
  echo "Some denoiser adaptations failed; inspect $EXP/logs/train" >&2
  exit 1
fi
touch "$EXP/ADAPTATION_COMPLETE"
