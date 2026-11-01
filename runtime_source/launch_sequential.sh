#!/bin/bash
# Sequential launcher for sleep and epilepsy (after emotion/erp finish)
# Run this after the current emotion and erp benchmarks complete.
# Usage: nohup bash launch_sequential.sh &

PROJ=/data2/ylhan2026/09_Benchmark_EEGDenoise
cd $PROJ
PY=/home/ylhan/.conda/envs/ylhan/bin/python
TS=$(date +%Y%m%d_%H%M%S)
LOG=$PROJ/logs

echo "[$TS] Waiting for emotion (GPU 0) and ERP (GPU 3) benchmarks to finish..."

# Wait for emotion benchmark
while ps aux | grep -v grep | grep -q "run_benchmark_v2.*emotion"; do
    sleep 60
done
echo "[$(date +%H:%M:%S)] Emotion benchmark finished. Starting sleep on GPU 0..."

# Launch sleep on GPU 0
PYTHONUNBUFFERED=1 nohup $PY -u run_benchmark_v2.py \
    --task sleep --gpu 0 --protocol A --snr_all \
    --classifier all --denoisers all \
    --save_dir $PROJ/results/original \
    > $LOG/bench_sleep_$(date +%Y%m%d_%H%M%S).log 2>&1 &
SLEEP_PID=$!
echo "  Sleep PID=$SLEEP_PID on GPU 0"

# Wait for ERP benchmark
while ps aux | grep -v grep | grep -q "run_benchmark_v2.*erp"; do
    sleep 60
done
echo "[$(date +%H:%M:%S)] ERP benchmark finished. Starting epilepsy on GPU 1..."

# Launch epilepsy on GPU 1
PYTHONUNBUFFERED=1 nohup $PY -u run_benchmark_v2.py \
    --task epilepsy --gpu 1 --protocol A --snr_all \
    --classifier all --denoisers all \
    --save_dir $PROJ/results/original \
    > $LOG/bench_epilepsy_$(date +%Y%m%d_%H%M%S).log 2>&1 &
EPILEPSY_PID=$!
echo "  Epilepsy PID=$EPILEPSY_PID on GPU 1"

echo "[$(date +%H:%M:%S)] All done. Waiting for sleep (PID=$SLEEP_PID) and epilepsy (PID=$EPILEPSY_PID)..."
wait
echo "[$(date +%H:%M:%S)] All benchmarks completed!"
