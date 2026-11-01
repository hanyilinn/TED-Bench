#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_rescnn_ct_exploratory_20260927
mkdir -p "$EXP/logs"
if [[ -e "$EXP/eval_driver.pid" ]] && kill -0 "$(cat "$EXP/eval_driver.pid")" 2>/dev/null; then
  echo "Existing evaluation driver: $(cat "$EXP/eval_driver.pid")"
  exit 0
fi
nohup bash -c 'set -e; EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_deap_rescnn_ct_exploratory_20260927; while [[ ! -e "$EXP/ADAPTATION_COMPLETE" ]]; do if ! kill -0 "$(cat "$EXP/driver.pid")" 2>/dev/null; then echo "Adaptation stopped before completion" >&2; exit 1; fi; sleep 60; done; bash "$EXP/code/run_emotion_deap_rescnn_ct_eval.sh"' \
  >"$EXP/logs/eval_driver.log" 2>&1 < /dev/null &
echo $! >"$EXP/eval_driver.pid"
echo "Started queued evaluation driver: $!"
