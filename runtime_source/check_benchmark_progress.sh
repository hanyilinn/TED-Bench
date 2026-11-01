#!/bin/bash
# Check progress of running benchmarks
LOGS=/data2/ylhan2026/09_Benchmark_EEGDenoise/logs
echo "=== Benchmark Progress ($(date)) ==="
echo ""

for TASK in emotion sleep epilepsy erp; do
    LOG=$(ls -t $LOGS/bench_${TASK}_*.log 2>/dev/null | head -1)
    if [ -z "$LOG" ]; then
        echo "[$TASK] No log found"
        continue
    fi
    SIZE=$(wc -c < "$LOG")
    if [ "$SIZE" -eq 0 ]; then
        echo "[$TASK] Waiting to start..."
        continue
    fi
    echo "[$TASK] $(du -h "$LOG" | cut -f1)"
    # Get last meaningful line
    LAST=$(tail -20 "$LOG" | grep -v "^$" | tail -3)
    echo "  $LAST"
    echo ""
done

echo "=== GPU Status ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>/dev/null | while read line; do
    echo "  GPU $line"
done

echo ""
echo "=== Result files ==="
find /data2/ylhan2026/09_Benchmark_EEGDenoise/results/original -name "protocol_A_*.json" -newer /data2/ylhan2026/09_Benchmark_EEGDenoise/launch_benchmarks.sh 2>/dev/null | sort
