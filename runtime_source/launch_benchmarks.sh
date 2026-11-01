#!/bin/bash
# Launch Protocol A benchmarks on 4 GPUs for remaining tasks
# Usage: bash launch_benchmarks.sh

set -e
PROJ=/data2/ylhan2026/09_Benchmark_EEGDenoise
cd $PROJ
PY=/home/ylhan/.conda/envs/ylhan/bin/python
TS=$(date +%Y%m%d_%H%M%S)
LOG=$PROJ/logs

mkdir -p $LOG $PROJ/results/original

echo "=== Launching benchmarks at $TS ==="

# GPU 0: emotion (DEAP, LOSO, 32 subjects)
echo "[GPU 0] emotion..."
PYTHONUNBUFFERED=1 nohup $PY -u run_benchmark_v2.py \
    --task emotion --gpu 0 --protocol A --snr_all \
    --classifier all --denoisers all \
    --save_dir $PROJ/results/original \
    > $LOG/bench_emotion_${TS}.log 2>&1 &
echo "  PID=$!"

# GPU 1: sleep (Sleep-EDFx, KFold)
echo "[GPU 1] sleep..."
PYTHONUNBUFFERED=1 nohup $PY -u run_benchmark_v2.py \
    --task sleep --gpu 1 --protocol A --snr_all \
    --classifier all --denoisers all \
    --save_dir $PROJ/results/original \
    > $LOG/bench_sleep_${TS}.log 2>&1 &
echo "  PID=$!"

# GPU 2: epilepsy (CHB-MIT, KFold)
echo "[GPU 2] epilepsy..."
PYTHONUNBUFFERED=1 nohup $PY -u run_benchmark_v2.py \
    --task epilepsy --gpu 2 --protocol A --snr_all \
    --classifier all --denoisers all \
    --save_dir $PROJ/results/original \
    > $LOG/bench_epilepsy_${TS}.log 2>&1 &
echo "  PID=$!"

# GPU 3: erp (ERPBci, LOSO)
echo "[GPU 3] erp..."
PYTHONUNBUFFERED=1 nohup $PY -u run_benchmark_v2.py \
    --task erp --gpu 3 --protocol A --snr_all \
    --classifier all --denoisers all \
    --save_dir $PROJ/results/original \
    > $LOG/bench_erp_${TS}.log 2>&1 &
echo "  PID=$!"

echo ""
echo "=== All launched! ==="
echo "Monitor:"
echo "  tail -f $LOG/bench_emotion_${TS}.log"
echo "  tail -f $LOG/bench_sleep_${TS}.log"
echo "  tail -f $LOG/bench_epilepsy_${TS}.log"
echo "  tail -f $LOG/bench_erp_${TS}.log"
echo ""
echo "  watch -n5 nvidia-smi"
echo ""
echo "Timestamp: $TS"
