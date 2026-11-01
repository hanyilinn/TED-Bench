#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
BASE_URL=https://data.nemar.org/nm000112/v1.1.3
for subject in 000 001 041 100; do
  sid=sub-$subject
  folder=$EXP/raw_pilot/$sid/eeg
  mkdir -p "$folder"
  for suffix in channels.tsv eeg.json events.json events.tsv; do
    name=${sid}_task-watchingVideoClips_${suffix}
    target=$folder/$name
    if [[ ! -s "$target" ]]; then
      curl -fLsS --retry 4 --retry-delay 5 \
        --output "$target.part" "$BASE_URL/$sid/eeg/$name"
      mv "$target.part" "$target"
    fi
  done
done
touch "$EXP/PILOT_METADATA_COMPLETE"
