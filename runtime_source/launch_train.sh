#!/bin/bash
cd /data2/ylhan2026/09_Benchmark_EEGDenoise
PYTHON=/home/ylhan/.conda/envs/ylhan/bin/python
export PYTHONUNBUFFERED=1

echo "=== Training Phase 1: All classifiers on all tasks ==="
echo "Start: $(date)"

# Task 1: MI-BCI on GPU 0
$PYTHON -u train_all_classifiers.py --task mi_bci --gpu 0 > logs/train_mi_v2.log 2>&1 &
PID1=$!
echo "GPU0: mi_bci PID=$PID1"

# Task 2: Emotion on GPU 1
$PYTHON -u train_all_classifiers.py --task emotion --gpu 1 > logs/train_emo_v2.log 2>&1 &
PID2=$!
echo "GPU1: emotion PID=$PID2"

# Task 3: Sleep on GPU 2
$PYTHON -u train_all_classifiers.py --task sleep --gpu 2 > logs/train_sleep_v2.log 2>&1 &
PID3=$!
echo "GPU2: sleep PID=$PID3"

# Task 4: Epilepsy on GPU 3
$PYTHON -u train_all_classifiers.py --task epilepsy --gpu 3 > logs/train_epi_v2.log 2>&1 &
PID4=$!
echo "GPU3: epilepsy PID=$PID4"

echo "All launched. Waiting..."
wait $PID1 $PID2 $PID3 $PID4
echo "Done: $(date)"
