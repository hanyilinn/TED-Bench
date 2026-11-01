#!/usr/bin/env bash
set -euo pipefail
project=/data2/ylhan2026/09_Benchmark_EEGDenoise
experiment="$project/experiments/emotion_feature_norm_v3_20260925"
code="$experiment/code"
lock="$experiment/analysis_v4_gcbnet/locked_chanz_v4_dgcnn_rule.json"
plan="$code/emotion_chanz_v4_holdout_protocol.json"
if [[ ! -f "$lock" ]]; then
  echo "refusing: conditional DGCNN transfer is not locked" >&2
  exit 2
fi
mkdir -p "$experiment/logs_expansion_dgcnn"
if pgrep -af run_emotion_feature_norm_v3_expansion.py | grep -F "$lock" >/dev/null; then
  echo "chanz v4 DGCNN transfer already running"
  pgrep -af run_emotion_feature_norm_v3_expansion.py | grep -F "$lock"
  exit 0
fi
nohup /usr/local/anaconda3/bin/python "$code/run_emotion_feature_norm_v3_expansion.py" \
  --lock "$lock" \
  --plan "$plan" \
  --experiment-root "$experiment" \
  --gpus 0 1 2 3 \
  > "$experiment/logs_expansion_dgcnn/queue.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$experiment/expansion_queue_dgcnn.pid"
echo "started chanz v4 DGCNN transfer pid=$pid"
