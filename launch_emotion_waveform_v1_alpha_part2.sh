#!/usr/bin/env bash
set -euo pipefail
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
export EMOTION_WINDOW_ROOT="$ROOT/emotion_waveforms_v3_f32_residual_dev"
export EMOTION_FEATURE_ROOT="$ROOT/emotion_features_v3_f32_residual_dev"
export PYTHONPATH="$ROOT/emotion_libeer${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0
cd "$ROOT"
for classifier in TSception DeepConvNet; do
  python3 "$EXP/code/eval_emotion_residual_alpha.py" \
    --dataset seed --split 2 --classifier "$classifier" --protocol frozen_clean \
    --denoisers EEGDnet EEGIFNet SimpleCNN --noise-types EOG EMG ECG motion \
    --snr -5 0 5 --alphas 0 0.05 0.1 0.2 0.35 0.5 1 --gpu 0 \
    --source-root "$EXP/results_dev_baseline" --out-root "$EXP/results_dev_alpha"
done
for classifier in TSception DeepConvNet; do
  python3 "$EXP/code/eval_emotion_residual_alpha.py" \
    --dataset seed --split 2 --classifier "$classifier" --protocol frozen_clean \
    --denoisers EEGDnet --denoised-condition-tag shared_sh8k \
    --noise-types EOG EMG ECG motion --snr -5 0 5 \
    --alphas 0 0.05 0.1 0.2 0.35 0.5 1 --gpu 0 \
    --source-root "$EXP/results_dev_baseline" \
    --out-root "$EXP/results_dev_alpha_ft_shared_sh8k"
done
