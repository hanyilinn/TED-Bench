#!/usr/bin/env bash
set -euo pipefail

project=/data2/ylhan2026/09_Benchmark_EEGDenoise
experiment="$project/experiments/deepsleepnet_full_grid_v1"
runner="$experiment/run_sleep_deepsleepnet_residual_grid_v1.py"

launch_one() {
  gpu=$1
  split=$2
  manifest="$experiment/outputs/sleepedf78/cross_night/$split/manifest.json"
  log="$experiment/logs/extra_gpu${gpu}_sleepedf78_cross_night_${split}.log"

  if test -f "$manifest" && grep -q '"status": "complete"' "$manifest"; then
    echo "skip complete split=$split"
    return 0
  fi
  if pgrep -af "$runner" | grep -q -- "--split $split"; then
    echo "skip running split=$split"
    return 0
  fi

  cd "$project"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    nohup python3 "$runner" \
      --dataset sleepedf78 --paradigm cross_night --split "$split" \
      --gpu 0 --alpha 0.2 --denoise-batch-size 16 \
      >"$log" 2>&1 </dev/null &
  pid=$!
  sleep 3
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "extra worker failed during launch: gpu=$gpu split=$split pid=$pid log=$log"
    tail -80 "$log"
    return 1
  fi
  echo "launched gpu=$gpu split=$split pid=$pid log=$log"
}

launch_one 0 476_N1
launch_one 3 476_N2
launch_one 1 475_N1
launch_one 3 475_N2
launch_one 1 474_N1
launch_one 3 474_N2
launch_one 0 473_N1
launch_one 1 473_N2
launch_one 1 472_N1
launch_one 1 472_N2
launch_one 0 471_N1
launch_one 2 471_N2
launch_one 1 470_N1
launch_one 3 470_N2
launch_one 0 467_N1
launch_one 1 467_N2
launch_one 0 466_N1
launch_one 1 466_N2
launch_one 2 465_N1
launch_one 0 465_N2
launch_one 3 464_N1
launch_one 1 464_N2
