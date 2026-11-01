#!/usr/bin/env bash
set -euo pipefail
project=/data2/ylhan2026/09_Benchmark_EEGDenoise
experiment="$project/experiments/emotion_chanz_simplecnn_v5_20260925"
code="$experiment/code"
mkdir -p "$experiment/logs"
if pgrep -af run_emotion_chanz_simplecnn_v5.py | grep -F "$experiment" >/dev/null; then
  echo "v5 session-3 stress test already running"
  exit 0
fi
nohup /usr/local/anaconda3/bin/python "$code/run_emotion_chanz_simplecnn_v5.py" \
  --lock "$experiment/lock.json" \
  --protocol "$code/emotion_chanz_simplecnn_v5_protocol.json" \
  --experiment-root "$experiment" \
  --gpus 0 1 2 3 \
  > "$experiment/logs/queue.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$experiment/queue.pid"
echo "started v5 session-3 stress test pid=$pid"
