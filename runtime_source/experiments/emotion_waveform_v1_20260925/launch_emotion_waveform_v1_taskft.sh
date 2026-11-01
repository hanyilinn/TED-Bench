#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
TAG=sh4k_b02_id5_v1
FT="$ROOT/emotion_libeer/stage1_idea2_ft/finetune_shared.py"
export PYTHONPATH="$ROOT/emotion_libeer${PYTHONPATH:+:$PYTHONPATH}"

noises=(EOG EMG ECG motion)
pids=()
for gpu in 0 1 2 3; do
  noise="${noises[$gpu]}"
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    cd "$ROOT"
    python3 "$FT" \
      --dataset seed \
      --models EEGDnet EEGIFNet SimpleCNN \
      --noise-types "$noise" \
      --parts $(seq 1 45) \
      --max-windows 4000 \
      --epochs 12 \
      --lr 1e-5 \
      --batch-size 256 \
      --lam-band 0.2 \
      --lam-id 5.0 \
      --tag "$TAG" \
      --device cuda:0
  ) >"$EXP/log_taskft_${TAG}_${noise}.log" 2>&1 &
  pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
