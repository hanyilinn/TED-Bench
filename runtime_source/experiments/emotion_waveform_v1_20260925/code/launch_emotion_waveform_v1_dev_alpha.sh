#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
SRC="$EXP/results_dev_baseline"
OUT="$EXP/results_dev_alpha"
LOG="$EXP/logs_dev_alpha"
mkdir -p "$OUT" "$LOG"

export EMOTION_WINDOW_ROOT="$ROOT/emotion_waveforms_v3_f32_residual_dev"
export EMOTION_FEATURE_ROOT="$ROOT/emotion_features_v3_f32_residual_dev"
export PYTHONPATH="$ROOT/emotion_libeer${PYTHONPATH:+:$PYTHONPATH}"

parts=(2 8 17 23)
pids=()
for gpu in 0 1 2 3; do
  part="${parts[$gpu]}"
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    cd "$ROOT"
    for classifier in TSception DeepConvNet; do
      python3 "$EXP/code/eval_emotion_residual_alpha.py" \
        --dataset seed \
        --split "$part" \
        --classifier "$classifier" \
        --protocol frozen_clean \
        --denoisers EEGDnet EEGIFNet SimpleCNN \
        --noise-types EOG EMG ECG motion \
        --snr -5 0 5 \
        --alphas 0 0.05 0.1 0.2 0.35 0.5 1 \
        --gpu 0 \
        --source-root "$SRC" \
        --out-root "$OUT"
    done
    for classifier in TSception DeepConvNet; do
      python3 "$EXP/code/eval_emotion_residual_alpha.py" \
        --dataset seed \
        --split "$part" \
        --classifier "$classifier" \
        --protocol frozen_clean \
        --denoisers EEGDnet \
        --denoised-condition-tag shared_sh8k \
        --noise-types EOG EMG ECG motion \
        --snr -5 0 5 \
        --alphas 0 0.05 0.1 0.2 0.35 0.5 1 \
        --gpu 0 \
        --source-root "$SRC" \
        --out-root "$EXP/results_dev_alpha_ft_shared_sh8k"
    done
  ) >"$LOG/part_${part}.log" 2>&1 &
  pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=1
done
exit "$rc"
