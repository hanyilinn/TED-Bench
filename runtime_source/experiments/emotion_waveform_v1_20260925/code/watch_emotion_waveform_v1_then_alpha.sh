#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
base_pid=$(cat "$EXP/launch_dev_baseline.pid")
while kill -0 "$base_pid" 2>/dev/null; do
  sleep 30
done

python3 - "$EXP/results_dev_baseline" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for part in (2, 8, 17, 23):
    path = root / 'dep' / f'dep_{part}' / 'manifest.json'
    manifest = json.loads(path.read_text())
    if manifest.get('status') != 'complete':
        raise SystemExit(f'baseline did not complete: {path}: {manifest.get("status")}')
    if set(manifest.get('results', {})) != {'TSception', 'DeepConvNet'}:
        raise SystemExit(f'incomplete classifiers: {path}')
PY

nohup bash "$EXP/code/launch_emotion_waveform_v1_dev_alpha.sh" \
  > "$EXP/launch_dev_alpha.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$EXP/launch_dev_alpha.pid"
printf 'alpha_started pid=%s\n' "$pid"
