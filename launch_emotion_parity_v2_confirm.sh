#!/usr/bin/env bash
set -euo pipefail

project=/data2/ylhan2026/09_Benchmark_EEGDenoise
experiment="$project/experiments/emotion_parity_v2_20260925"
code="$experiment/code"
rule="$experiment/analysis_dev_endpoint_exact/locked_rule_gcbnet.json"

if pgrep -f "run_emotion_parity_v2.py --stage confirm" >/dev/null; then
  echo "confirmation launcher already running"
  pgrep -af "run_emotion_parity_v2.py --stage confirm"
  exit 0
fi

nohup /usr/local/anaconda3/bin/python "$code/run_emotion_parity_v2.py" \
  --stage confirm \
  --protocol "$code/emotion_parity_v2_protocol.json" \
  --rule "$rule" \
  --experiment-root "$experiment" \
  --gpus 0 0 0 1 1 1 2 3 \
  --queue-label confirm \
  > "$experiment/logs/confirm_queue.log" 2>&1 < /dev/null &

pid=$!
echo "$pid" > "$experiment/run_manifests/confirm_queue.pid"
echo "started confirmation pid=$pid"
