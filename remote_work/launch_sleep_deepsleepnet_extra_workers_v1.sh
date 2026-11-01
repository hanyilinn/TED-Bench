#!/usr/bin/env bash
set -euo pipefail

project=/data2/ylhan2026/09_Benchmark_EEGDenoise
experiment="$project/experiments/deepsleepnet_full_grid_v1"
runner="$experiment/run_sleep_deepsleepnet_residual_grid_v1.py"
mkdir -p "$experiment/logs"
pids=()

launch_one() {
  gpu=$1
  split=$2
  log="$experiment/logs/extra_gpu${gpu}_sleepedf78_cross_night_${split}.log"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    nohup python3 "$runner" \
      --dataset sleepedf78 --paradigm cross_night --split "$split" \
      --gpu 0 --alpha 0.2 --denoise-batch-size 16 \
      >"$log" 2>&1 </dev/null &
  pid=$!
  pids+=("$pid")
  echo "gpu=$gpu split=$split pid=$pid log=$log"
}

cd "$project"
launch_one 0 477_N2
launch_one 3 477_N1
sleep 5
for pid in "${pids[@]}"; do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "extra worker failed during launch: pid=$pid"
    exit 1
  fi
done
echo "all extra workers survived launch gate"
