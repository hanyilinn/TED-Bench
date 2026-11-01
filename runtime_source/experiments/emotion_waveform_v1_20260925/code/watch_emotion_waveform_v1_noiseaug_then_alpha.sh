#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
while [[ ! -s "$EXP/launch_dev_noiseaug.pid" ]]; do sleep 30; done
pid=$(cat "$EXP/launch_dev_noiseaug.pid")
while kill -0 "$pid" 2>/dev/null; do sleep 30; done

export EMOTION_WINDOW_ROOT="$ROOT/emotion_waveforms_v3_f32_residual_dev"
export EMOTION_FEATURE_ROOT="$ROOT/emotion_features_v3_f32_residual_dev"
export PYTHONPATH="$ROOT/emotion_libeer${PYTHONPATH:+:$PYTHONPATH}"
SRC="$EXP/results_dev_noiseaug_window_global_z"
OUT="$EXP/results_dev_noiseaug_alpha_window_global_z"
parts=(2 8 17 23)
pids=()
for gpu in 0 1 2 3; do
  part="${parts[$gpu]}"
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    cd "$ROOT"
    for classifier in TSception DeepConvNet; do
      python3 "$EXP/code/eval_emotion_residual_alpha.py" \
        --dataset seed --split "$part" --classifier "$classifier" \
        --protocol noise_augmented \
        --denoisers EEGDnet EEGIFNet SimpleCNN \
        --noise-types EOG EMG ECG motion --snr -5 0 5 \
        --alphas 0 0.05 0.1 0.2 0.35 0.5 1 \
        --gpu 0 --source-root "$SRC" --out-root "$OUT"
    done
  ) >"$EXP/log_noiseaug_alpha_part_${part}.log" 2>&1 &
  pids+=("$!")
done
rc=0
for apid in "${pids[@]}"; do wait "$apid" || rc=1; done
if [[ "$rc" -ne 0 ]]; then exit "$rc"; fi

python3 "$EXP/code/analyze_emotion_waveform_v1_dev.py" \
  --source-root "$SRC" --alpha-root "$OUT" \
  --out-dir "$EXP/analysis_dev_noiseaug_alpha_window_global_z" \
  --protocol noise_augmented
python3 "$EXP/code/analyze_emotion_waveform_artifact_alpha_dev.py" \
  --source-root "$SRC" --alpha-root "$OUT" \
  --out "$EXP/analysis_dev_noiseaug_artifact_window_global_z.json" \
  --protocol noise_augmented
printf 'noiseaug_analysis_complete\n'
