#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
OUT="$EXP/smoke_train_channel_z"
export EMOTION_WINDOW_ROOT="$ROOT/emotion_waveforms_v3_f32_residual_dev"
export EMOTION_FEATURE_ROOT="$ROOT/emotion_features_v3_f32_residual_dev"
export PYTHONPATH="$ROOT/emotion_libeer${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0
cd "$ROOT"
python3 "$EXP/code/run_emotion_waveform_v1_tune.py" run \
  --dataset seed --paradigm dep --split 2 \
  --classifiers TSception DeepConvNet \
  --clean-domain clean_rt --only-frozen --eval-clean \
  --wave-norm train_channel_z --epochs 1 --gpu 0 --out-root "$OUT"
