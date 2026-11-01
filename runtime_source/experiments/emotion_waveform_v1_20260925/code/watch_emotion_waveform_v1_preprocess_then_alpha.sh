#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
while [[ ! -s "$EXP/launch_dev_preprocess.pid" ]]; do
  # The conditional watcher exits without this file when preprocessing is not
  # needed; in that case this watcher should remain idle and harmless.
  sleep 30
done
pid=$(cat "$EXP/launch_dev_preprocess.pid")
while kill -0 "$pid" 2>/dev/null; do
  sleep 30
done

python3 - "$EXP" <<'PY'
import json, pathlib, sys
exp = pathlib.Path(sys.argv[1])
for norm in ('train_channel_z', 'window_global_z'):
    root = exp / f'results_dev_preprocess_{norm}'
    for part in (2, 8, 17, 23):
        p = root / 'dep' / f'dep_{part}' / 'manifest.json'
        m = json.loads(p.read_text())
        if m.get('status') != 'complete':
            raise SystemExit(f'preprocess incomplete: {p}: {m.get("status")}')
PY

nohup bash "$EXP/code/launch_emotion_waveform_v1_preprocess_alpha.sh" \
  > "$EXP/launch_dev_preprocess_alpha.log" 2>&1 < /dev/null &
alpha_pid=$!
printf '%s\n' "$alpha_pid" > "$EXP/launch_dev_preprocess_alpha.pid"
printf 'preprocess_alpha_started pid=%s\n' "$alpha_pid"
