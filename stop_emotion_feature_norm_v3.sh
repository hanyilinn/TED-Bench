#!/usr/bin/env bash
set -euo pipefail

parent=836064
experiment=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_feature_norm_v3_20260925

if [[ -r "/proc/$parent/cmdline" ]]; then
  parent_cmd=$(tr '\0' ' ' < "/proc/$parent/cmdline")
  if [[ "$parent_cmd" == *run_emotion_feature_norm_v3.py* && "$parent_cmd" == *"$experiment"* ]]; then
    for child in $(pgrep -P "$parent" || true); do
      child_cmd=$(tr '\0' ' ' < "/proc/$child/cmdline" 2>/dev/null || true)
      if [[ "$child_cmd" == *run_artifact_split.py* && "$child_cmd" == *"$experiment"* ]]; then
        echo "TERM child $child $child_cmd"
        kill -TERM "$child"
      fi
    done
    echo "TERM parent $parent $parent_cmd"
    kill -TERM "$parent"
  else
    echo "refusing: PID $parent command does not match the v3 experiment" >&2
    exit 2
  fi
else
  echo "v3 parent already absent"
fi

sleep 2
pgrep -af 'run_emotion_feature_norm_v3.py|run_artifact_split.py' || true
