#!/usr/bin/env bash
set -euo pipefail

project=/data2/ylhan2026/09_Benchmark_EEGDenoise
experiment="$project/experiments/emotion_parity_v2_20260925"
code="$experiment/code"
mkdir -p "$experiment/logs"

if pgrep -f "run_emotion_parity_v2.py --stage dev" >/dev/null; then
  echo "development launcher already running"
  pgrep -af "run_emotion_parity_v2.py --stage dev"
  exit 0
fi

nohup /usr/local/anaconda3/bin/python "$code/run_emotion_parity_v2.py" \
  --stage dev \
  --protocol "$code/emotion_parity_v2_protocol.json" \
  --experiment-root "$experiment" \
  --gpus 0 0 1 1 \
  > "$experiment/logs/dev_queue.log" 2>&1 < /dev/null &

pid=$!
echo "$pid" > "$experiment/run_manifests/dev_queue.pid"
echo "started pid=$pid"
