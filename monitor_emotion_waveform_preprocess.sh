#!/usr/bin/env bash
set -u
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_waveform_v1_20260925
echo "running=$(pgrep -fc run_emotion_waveform_v1_tune.py || true)"
for norm in train_channel_z window_global_z; do
  for part in 2 8 17 23; do
    root="$EXP/results_dev_preprocess_${norm}"
    manifest="$root/dep/dep_${part}/manifest.json"
    log="$EXP/logs_dev_preprocess_${norm}/part_${part}.log"
    if [[ -f "$manifest" ]]; then
      python3 - "$norm" "$part" "$manifest" <<'PY'
import json, sys
norm, part, path = sys.argv[1:]
try:
    m = json.load(open(path))
    print(f'{norm} part={part} status={m.get("status")} classifiers=' +
          (','.join(m.get('results', {})) or '-'))
except Exception as exc:
    print(f'{norm} part={part} manifest_error={exc}')
PY
    tr '\r' '\n' < "$log" | grep -E 'Train Epoch' | tail -n 1
    tr '\r' '\n' < "$log" | grep -E 'eval state|complete|Traceback|Error|CUDA out' | tail -n 1
  else
    echo "$norm part=$part status=no_manifest"
  fi
done
done
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu \
  --format=csv,noheader
