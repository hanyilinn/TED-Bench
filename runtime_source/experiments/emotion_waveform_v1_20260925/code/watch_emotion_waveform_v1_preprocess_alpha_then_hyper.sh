#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_waveform_v1_20260925"
while [[ ! -s "$EXP/launch_dev_preprocess_alpha.pid" ]]; do sleep 30; done
pid=$(cat "$EXP/launch_dev_preprocess_alpha.pid")
while kill -0 "$pid" 2>/dev/null; do sleep 30; done

for norm in train_channel_z window_global_z; do
  python3 "$EXP/code/analyze_emotion_waveform_v1_dev.py" \
    --source-root "$EXP/results_dev_preprocess_${norm}" \
    --alpha-root "$EXP/results_dev_preprocess_alpha_${norm}" \
    --out-dir "$EXP/analysis_dev_preprocess_alpha_${norm}"
done
python3 "$EXP/code/select_emotion_waveform_v1_dev.py" \
  --experiment "$EXP" --out "$EXP/selected_dev_pre_hyper.json"

if python3 - "$EXP/selected_dev_pre_hyper.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))['selected']
raise SystemExit(0 if all(m[x]['development_gate_pass']
                          for x in ('TSception', 'DeepConvNet')) else 1)
PY
then
  echo 'both waveform decoders passed before hyperparameter screen'
  exit 0
fi

nohup bash "$EXP/code/launch_emotion_waveform_v1_dev_hyper.sh" \
  > "$EXP/launch_dev_hyper.log" 2>&1 < /dev/null &
hyper_pid=$!
printf '%s\n' "$hyper_pid" > "$EXP/launch_dev_hyper.pid"
printf 'hyper_started pid=%s\n' "$hyper_pid"
