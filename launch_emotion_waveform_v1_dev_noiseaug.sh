#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
OUT="$EXP/results_dev_noiseaug_window_global_z"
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
    python3 "$EXP/code/run_emotion_waveform_v1_tune.py" run \
      --dataset seed --paradigm dep --split "$part" \
      --classifiers TSception DeepConvNet --clean-domain clean_rt \
      --denoisers EEGDnet EEGIFNet SimpleCNN \
      --noise-types EOG EMG ECG motion --snr -5 0 5 \
      --noise-aug-only --wave-norm window_global_z --gpu 0 \
      --out-root "$OUT"
  ) >"$EXP/log_noiseaug_window_part_${part}.log" 2>&1 &
  pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
