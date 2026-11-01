#!/usr/bin/env bash
set -euo pipefail
root=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_chanz_residual_v6_20260925
archive="$root/failed_dtype_gate"
if pgrep -af run_emotion_chanz_residual_v6.py | grep -F "$root" >/dev/null; then
  echo "refusing: v6 runner still active" >&2
  exit 2
fi
mkdir -p "$archive"
for name in logs queue.json queue.pid; do
  if [[ -e "$root/$name" ]]; then
    if [[ -e "$archive/$name" ]]; then
      echo "refusing: archive target exists: $archive/$name" >&2
      exit 3
    fi
    mv "$root/$name" "$archive/$name"
  fi
done
mkdir -p "$root/logs"
echo "archived zero-metric dtype-gate failure at $archive"
