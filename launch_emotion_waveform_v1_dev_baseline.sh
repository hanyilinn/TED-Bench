#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
CODE="$EXP/code"
OUT="$EXP/results_dev_baseline"
LOG="$EXP/logs_dev_baseline"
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
    python3 "$CODE/run_emotion_waveform_v1.py" run \
      --dataset seed \
      --paradigm dep \
      --split "$part" \
      --classifiers TSception DeepConvNet \
      --clean-domain clean_rt \
      --denoisers EEGDnet EEGIFNet SimpleCNN \
      --noise-types EOG EMG ECG motion \
      --snr -5 0 5 \
      --only-frozen \
      --gpu 0 \
      --out-root "$OUT"
  ) >"$LOG/part_${part}.log" 2>&1 &
  pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=1
done
exit "$rc"
