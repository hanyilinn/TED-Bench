#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
export EMOTION_WINDOW_ROOT="$ROOT/emotion_waveforms_v3_f32_residual_dev"
export EMOTION_FEATURE_ROOT="$ROOT/emotion_features_v3_f32_residual_dev"
export PYTHONPATH="$ROOT/emotion_libeer${PYTHONPATH:+:$PYTHONPATH}"

parts=(2 8 17 23)
norms=(train_channel_z window_global_z)
pids=()
for norm in "${norms[@]}"; do
  out="$EXP/results_dev_preprocess_${norm}"
  log="$EXP/logs_dev_preprocess_${norm}"
  mkdir -p "$out" "$log"
  for gpu in 0 1 2 3; do
    part="${parts[$gpu]}"
    (
      export CUDA_VISIBLE_DEVICES="$gpu"
      cd "$ROOT"
      python3 "$EXP/code/run_emotion_waveform_v1_tune.py" run \
        --dataset seed --paradigm dep --split "$part" \
        --classifiers TSception DeepConvNet \
        --clean-domain clean_rt \
        --denoisers EEGDnet EEGIFNet SimpleCNN \
        --noise-types EOG EMG ECG motion --snr -5 0 5 \
        --only-frozen --wave-norm "$norm" --gpu 0 --out-root "$out"
    ) >"$log/part_${part}.log" 2>&1 &
    pids+=("$!")
  done
done

rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=1
done
exit "$rc"
