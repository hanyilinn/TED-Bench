#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
TAG=sh4k_b02_id5_v1
CKPT="$ROOT/denoisers/checkpoints_finetuned/emotion_seed_shared_${TAG}"
PREP="$ROOT/emotion_libeer/stage1_idea2_ft/prep_ft_features_waveform_v1.py"
SRC="$EXP/results_dev_preprocess_window_global_z"
OUT="$EXP/results_dev_taskft_alpha_${TAG}_window_global_z"

while [[ ! -s "$EXP/launch_taskft_${TAG}.pid" ]]; do sleep 30; done
pid=$(cat "$EXP/launch_taskft_${TAG}.pid")
while kill -0 "$pid" 2>/dev/null; do sleep 30; done

missing=0
for noise in EOG EMG ECG motion; do
  for den in EEGDnet EEGIFNet SimpleCNN; do
    if [[ ! -s "$CKPT/${noise}_${den}_finetuned.pkl" ]]; then
      printf 'missing_checkpoint %s/%s\n' "$noise" "$den" >&2
      missing=1
    fi
  done
done
if [[ "$missing" -ne 0 ]]; then exit 2; fi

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
    python3 "$PREP" \
      --dataset seed --parts "$part" \
      --noise-types EOG EMG ECG motion \
      --denoisers EEGDnet EEGIFNet SimpleCNN \
      --snr -5 0 5 --device cuda:0 \
      --tag "$TAG" --shared --emit-windows
  ) >"$EXP/log_taskft_materialize_${TAG}_part_${part}.log" 2>&1 &
  pids+=("$!")
done
rc=0
for mpid in "${pids[@]}"; do wait "$mpid" || rc=1; done
if [[ "$rc" -ne 0 ]]; then exit "$rc"; fi

pids=()
for gpu in 0 1 2 3; do
  part="${parts[$gpu]}"
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    cd "$ROOT"
    python3 "$EXP/code/eval_emotion_residual_alpha.py" \
      --dataset seed --split "$part" --classifier DeepConvNet \
      --protocol frozen_clean \
      --denoisers EEGDnet EEGIFNet SimpleCNN \
      --denoised-condition-tag "shared_${TAG}" \
      --noise-types EOG EMG ECG motion --snr -5 0 5 \
      --alphas 0 0.05 0.1 0.2 0.35 0.5 1 \
      --gpu 0 --source-root "$SRC" --out-root "$OUT"
  ) >"$EXP/log_taskft_alpha_${TAG}_part_${part}.log" 2>&1 &
  pids+=("$!")
done
rc=0
for epid in "${pids[@]}"; do wait "$epid" || rc=1; done
if [[ "$rc" -ne 0 ]]; then exit "$rc"; fi

python3 "$EXP/code/analyze_emotion_waveform_v1_dev.py" \
  --source-root "$SRC" --alpha-root "$OUT" \
  --out-dir "$EXP/analysis_dev_taskft_alpha_${TAG}_window_global_z" \
  --protocol frozen_clean
python3 "$EXP/code/analyze_emotion_waveform_artifact_alpha_dev.py" \
  --source-root "$SRC" --alpha-root "$OUT" \
  --out "$EXP/analysis_dev_taskft_artifact_${TAG}_window_global_z.json" \
  --protocol frozen_clean
printf 'taskft_analysis_complete\n'
