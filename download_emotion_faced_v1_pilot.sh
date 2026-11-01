#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_faced_v1_20260926
BASE_URL=https://data.nemar.org/nm000112/v1.1.3
subjects=(000 001 041 100)

mkdir -p "$EXP/raw_pilot" "$EXP/logs"
test -s "$EXP/code/emotion_faced_v1_external_protocol_20260926.json"
test -s "$EXP/code/emotion_faced_v1_allocation_20260926.json"

fetch_subject() {
  local subject=$1
  local sid=sub-$subject
  local folder=$EXP/raw_pilot/$sid/eeg
  mkdir -p "$folder"
  for suffix in channels.tsv eeg.json events.json events.tsv; do
    local name=${sid}_task-watchingVideoClips_${suffix}
    local target=$folder/$name
    if [[ ! -s "$target" ]]; then
      curl -fLsS --retry 4 --retry-delay 5 \
        --output "$target.part" "$BASE_URL/$sid/eeg/$name"
      mv "$target.part" "$target"
    fi
  done
  local name=${sid}_task-watchingVideoClips_eeg.bdf
  local target=$folder/$name
  if [[ ! -s "$target" ]]; then
    curl -fL --retry 4 --retry-delay 10 --retry-all-errors \
      --continue-at - --output "$target.part" \
      "$BASE_URL/$sid/eeg/$name" \
      >"$EXP/logs/${sid}_download.log" 2>&1
    mv "$target.part" "$target"
  fi
  sha256sum "$folder"/* >"$EXP/logs/${sid}_sha256.txt"
  echo "[download] complete $sid $(wc -c <"$target") bytes" >&2
}

# Two bounded transfers avoid unnecessary load on the public archive.
fetch_subject 000 &
p0=$!
fetch_subject 001 &
p1=$!
wait "$p0"
wait "$p1"
fetch_subject 041 &
p2=$!
fetch_subject 100 &
p3=$!
wait "$p2"
wait "$p3"
touch "$EXP/PILOT_DOWNLOAD_COMPLETE"
