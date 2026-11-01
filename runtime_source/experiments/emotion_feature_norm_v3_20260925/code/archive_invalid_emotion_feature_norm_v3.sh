#!/usr/bin/env bash
set -euo pipefail

root=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_feature_norm_v3_20260925
archive="$root/invalid_pre_fix"

if pgrep -af run_emotion_feature_norm_v3.py | grep -F "$root" >/dev/null; then
  echo "refusing: v3 orchestrator is still running" >&2
  exit 2
fi
if pgrep -af run_artifact_split.py | grep -F "$root" >/dev/null; then
  echo "refusing: a v3 split runner is still running" >&2
  exit 3
fi

mkdir -p "$archive"
for name in results_bandz results_chanz results_winz results_zscore logs queue.json queue.pid; do
  if [[ -e "$root/$name" ]]; then
    if [[ -e "$archive/$name" ]]; then
      echo "refusing: archive target already exists: $archive/$name" >&2
      exit 4
    fi
    mv "$root/$name" "$archive/$name"
  fi
done
mkdir -p "$root/logs"
echo "invalid pre-fix outputs retained at $archive"
