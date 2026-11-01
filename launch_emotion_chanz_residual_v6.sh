#!/usr/bin/env bash
set -euo pipefail
project=/data2/ylhan2026/09_Benchmark_EEGDenoise
experiment="$project/experiments/emotion_chanz_residual_v6_20260925"
code="$experiment/code"
v5="$project/experiments/emotion_chanz_simplecnn_v5_20260925"
mkdir -p "$experiment/logs"
if pgrep -af run_emotion_chanz_residual_v6.py | grep -F "$experiment" >/dev/null; then
  echo "v6 residual evaluation already running"
  exit 0
fi
nohup /usr/local/anaconda3/bin/python "$code/run_emotion_chanz_residual_v6.py" \
  --experiment-root "$experiment" \
  --source-root "$v5/results" \
  --v5-lock "$v5/lock.json" \
  --protocol "$code/emotion_chanz_residual_v6_protocol.json" \
  --amendment "$code/emotion_chanz_residual_v6_implementation_amendment.json" \
  --evaluator "$code/eval_emotion_chanz_residual_v6.py" \
  --gpus 0 1 2 3 \
  > "$experiment/logs/queue.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$experiment/queue.pid"
echo "started v6 residual evaluation pid=$pid"
