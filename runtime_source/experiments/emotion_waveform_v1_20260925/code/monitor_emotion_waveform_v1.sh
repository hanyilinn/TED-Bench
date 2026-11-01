#!/usr/bin/env bash
set -u

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_waveform_v1_20260925
echo "running=$(pgrep -fc run_emotion_waveform_v1.py || true)"
for part in 2 8 17 23; do
  manifest="$EXP/results_dev_baseline/dep/dep_${part}/manifest.json"
  log="$EXP/logs_dev_baseline/part_${part}.log"
  if [[ -f "$manifest" ]]; then
    python3 - "$part" "$manifest" <<'PY'
import json, sys
p, path = sys.argv[1:]
try:
    m = json.load(open(path))
    done = ','.join(m.get('results', {}).keys()) or '-'
    print(f'part={p} status={m.get("status")} classifiers={done}')
except Exception as exc:
    print(f'part={p} manifest_error={exc}')
PY
  else
    echo "part=$part status=no_manifest"
  fi
  if [[ -f "$log" ]]; then
    tr '\r' '\n' < "$log" | grep -E 'Train Epoch' | tail -n 1
    tr '\r' '\n' < "$log" | grep -E 'eval state|complete|Traceback|Error|CUDA out' | tail -n 1
  fi
done
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu \
  --format=csv,noheader
