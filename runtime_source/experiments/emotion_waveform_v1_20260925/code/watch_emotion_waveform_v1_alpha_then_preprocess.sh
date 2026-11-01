#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
while [[ ! -s "$EXP/launch_dev_alpha.pid" ]]; do
  sleep 30
done
alpha_pid=$(cat "$EXP/launch_dev_alpha.pid")
while kill -0 "$alpha_pid" 2>/dev/null; do
  sleep 30
done

python3 "$EXP/code/analyze_emotion_waveform_v1_dev.py" \
  --source-root "$EXP/results_dev_baseline" \
  --alpha-root "$EXP/results_dev_alpha" \
  --out-dir "$EXP/analysis_dev_alpha"
python3 "$EXP/code/analyze_emotion_waveform_v1_dev.py" \
  --source-root "$EXP/results_dev_baseline" \
  --alpha-root "$EXP/results_dev_alpha_ft_shared_sh8k" \
  --out-dir "$EXP/analysis_dev_alpha_ft_shared_sh8k"

if python3 - "$EXP/analysis_dev_alpha/summary.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
raise SystemExit(0 if all(m['selected'].get(x) is not None
                          for x in ('TSception', 'DeepConvNet')) else 1)
PY
then
  echo 'both baseline decoders passed development; preprocessing screen not started'
  exit 0
fi

nohup bash "$EXP/code/launch_emotion_waveform_v1_dev_preprocess.sh" \
  > "$EXP/launch_dev_preprocess.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$EXP/launch_dev_preprocess.pid"
printf 'preprocess_started pid=%s\n' "$pid"
