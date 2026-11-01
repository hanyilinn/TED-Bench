#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
export EMOTION_WINDOW_ROOT="$ROOT/emotion_waveforms_v3_f32_residual_dev"
export EMOTION_FEATURE_ROOT="$ROOT/emotion_features_v3_f32_residual_dev"
export PYTHONPATH="$ROOT/emotion_libeer${PYTHONPATH:+:$PYTHONPATH}"

plans=()
for part in 2 8 17 23; do
  plan="$EXP/noiseaug_plan_part_${part}.json"
  python3 "$EXP/code/run_emotion_waveform_v1_tune.py" plan \
    --dataset seed --paradigm dep --split "$part" >"$plan"
  plans+=("$plan")
done

python3 "$EXP/code/filter_emotion_noise_needs.py" \
  --inputs "${plans[@]}" --out "$EXP/noiseaug_noisy_needs.json"

cd "$ROOT"
python3 "$ROOT/emotion_libeer/prepare_denoised_features.py" \
  --dataset seed --needs "$EXP/noiseaug_noisy_needs.json" \
  --workers 8 --emit-windows --window-dtype float32
