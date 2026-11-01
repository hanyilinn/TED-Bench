#!/usr/bin/env bash
set -euo pipefail
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_rescnn_ct_exploratory_20260927
if [[ ! -e "$EXP/ADAPTATION_COMPLETE" ]]; then
  echo "Wait for all eight adaptation checkpoints" >&2
  exit 2
fi
mkdir -p "$EXP/logs/eval"
subjects=(2 3 4 6 7 8 10 11 12 15 18 19 20 22 23 24 26 27 28 31)
pids=()
job=0
for subject in "${subjects[@]}"; do
  gpu=$((job % 4))
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python3 "$EXP/code/run_emotion_deap_rescnn_ct_eval.py" \
    --stage evaluate --subjects "$subject" --device cuda:0 \
    >"$EXP/logs/eval/sub${subject}.log" 2>&1 &
  pids+=("$!")
  job=$((job + 1))
  if (( ${#pids[@]} == 4 )); then
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status != 0 )); then
      echo "Evaluation batch failed; inspect $EXP/logs/eval" >&2
      exit 1
    fi
    pids=()
  fi
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi
python3 "$EXP/code/run_emotion_deap_rescnn_ct_eval.py" \
  --stage analyze --device cpu >"$EXP/logs/analyze.log" 2>&1
touch "$EXP/EXPLORATORY_EVALUATION_COMPLETE"
