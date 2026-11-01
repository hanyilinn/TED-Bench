#!/usr/bin/env bash
set -euo pipefail

project=/data2/ylhan2026/09_Benchmark_EEGDenoise
experiment="$project/experiments/emotion_parity_v2_20260925"
code="$experiment/code"

if pgrep -f "run_emotion_parity_v2.py --stage dev.*--queue-label dev_accel" >/dev/null; then
  echo "development accelerator already running"
  pgrep -af "run_emotion_parity_v2.py --stage dev.*--queue-label dev_accel"
  exit 0
fi

nohup /usr/local/anaconda3/bin/python "$code/run_emotion_parity_v2.py" \
  --stage dev \
  --protocol "$code/emotion_parity_v2_protocol.json" \
  --experiment-root "$experiment" \
  --splits 17 23 \
  --gpus 2 3 \
  --queue-label dev_accel \
  > "$experiment/logs/dev_accel_queue.log" 2>&1 < /dev/null &

pid=$!
echo "$pid" > "$experiment/run_manifests/dev_accel_queue.pid"
echo "started accelerator pid=$pid"
