#!/usr/bin/env bash
set -euo pipefail
cd /data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/dsn_alpha_pilot_20260923
gpu=$1
for (( i=0; i<720; i++ )); do
  if grep -q ^QUEUE_COMPLETE logs/aware_full_worker${gpu}.log; then
    echo AWARE_QUEUE_COMPLETE gpu=$gpu $(date -Is)
    export CUDA_VISIBLE_DEVICES=$gpu
    exec bash dsn_snr_m5_queue.sh snr_m5_tasks_gpu${gpu}.txt
  fi
  sleep 10
done
echo TIMEOUT_WAITING_FOR_AWARE gpu=$gpu $(date -Is) >&2
exit 1
