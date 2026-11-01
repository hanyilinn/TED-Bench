#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
SEL="$EXP/selected_dev_pre_hyper.json"
export EMOTION_WINDOW_ROOT="$ROOT/emotion_waveforms_v3_f32_residual_dev"
export EMOTION_FEATURE_ROOT="$ROOT/emotion_features_v3_f32_residual_dev"
export PYTHONPATH="$ROOT/emotion_libeer${PYTHONPATH:+:$PYTHONPATH}"

ts_norm=$(python3 -c "import json; print(json.load(open('$SEL'))['selected']['TSception']['wave_norm'])")
dc_norm=$(python3 -c "import json; print(json.load(open('$SEL'))['selected']['DeepConvNet']['wave_norm'])")
parts=(2 8 17 23)
pids=()
for gpu in 0 1 2 3; do
  part="${parts[$gpu]}"
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    cd "$ROOT"
    for spec in 3e-4:16 3e-4:32 1e-3:32; do
      lr=${spec%%:*}; bs=${spec##*:}; tag="lr${lr}_bs${bs}"
      out="$EXP/results_dev_hyper_TSception_${tag}"
      mkdir -p "$out"
      python3 "$EXP/code/run_emotion_waveform_v1_tune.py" run \
        --dataset seed --paradigm dep --split "$part" \
        --classifiers TSception --clean-domain clean_rt \
        --denoisers EEGDnet EEGIFNet SimpleCNN \
        --noise-types EOG EMG ECG motion --snr -5 0 5 \
        --only-frozen --wave-norm "$ts_norm" --lr "$lr" \
        --batch-size "$bs" --gpu 0 --out-root "$out"
    done
  ) >"$EXP/log_hyper_TSception_part_${part}.log" 2>&1 &
  pids+=("$!")
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    cd "$ROOT"
    for spec in 3e-4:32 3e-4:64 1e-3:64; do
      lr=${spec%%:*}; bs=${spec##*:}; tag="lr${lr}_bs${bs}"
      out="$EXP/results_dev_hyper_DeepConvNet_${tag}"
      mkdir -p "$out"
      python3 "$EXP/code/run_emotion_waveform_v1_tune.py" run \
        --dataset seed --paradigm dep --split "$part" \
        --classifiers DeepConvNet --clean-domain clean_rt \
        --denoisers EEGDnet EEGIFNet SimpleCNN \
        --noise-types EOG EMG ECG motion --snr -5 0 5 \
        --only-frozen --wave-norm "$dc_norm" --lr "$lr" \
        --batch-size "$bs" --gpu 0 --out-root "$out"
    done
  ) >"$EXP/log_hyper_DeepConvNet_part_${part}.log" 2>&1 &
  pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=1
done
exit "$rc"
