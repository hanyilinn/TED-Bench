#!/usr/bin/env bash
set -euo pipefail
project=/data2/ylhan2026/09_Benchmark_EEGDenoise
experiment="$project/experiments/emotion_feature_norm_v3_20260925"
code="$experiment/code"
mkdir -p "$experiment/logs"
if pgrep -f "run_emotion_feature_norm_v3.py" >/dev/null; then
  echo "feature-normalization screen already running"
  pgrep -af "run_emotion_feature_norm_v3.py"
  exit 0
fi
nohup /usr/local/anaconda3/bin/python "$code/run_emotion_feature_norm_v3.py" \
  --protocol "$code/emotion_feature_norm_v3_protocol.json" \
  --experiment-root "$experiment" \
  --gpus 0 1 2 3 \
  > "$experiment/logs/queue.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$experiment/queue.pid"
echo "started feature-normalization screen pid=$pid"
