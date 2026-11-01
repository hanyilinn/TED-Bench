#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_deap_v1_20260926"
RUN="$EXP/code/run_emotion_deap_v1.py"
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
subjects=(0 14 16 30)
endpoints=(V V A A)
decoders=(TSception DeepConvNet TSception DeepConvNet)
pids=()

for gpu in 0 1 2 3; do
  endpoint="${endpoints[$gpu]}"
  decoder="${decoders[$gpu]}"
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    export OMP_NUM_THREADS=1
    cd "$ROOT"
    python3 "$RUN" --stage train --source-root "$SOURCE" \
      --experiment-root "$EXP" --subjects "${subjects[@]}" \
      --endpoint "$endpoint" --decoder "$decoder" --device cuda:0
  ) >"$EXP/log_train_${endpoint}_${decoder}.log" 2>&1 &
  pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
