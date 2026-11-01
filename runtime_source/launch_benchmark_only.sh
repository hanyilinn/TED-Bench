#!/bin/bash
# Launch benchmark only (base checkpoints) across all 5 tasks on 4 GPUs.
# Conda env: ylhan
#
# Protocol A_v2, all default classifiers, the six fast denoisers
# (--denoisers all -> DEFAULT_DENOISERS), all 4 noise types, all 11 SNR
# levels. Results go to results/full_<date>/.
set -e
CONDA_ENV="ylhan"
PROJ="/data2/ylhan2026/09_Benchmark_EEGDenoise"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SAVE_DIR="$PROJ/results/full_${TIMESTAMP}"
cd "$PROJ"

echo "============================================"
echo " 5-Task EEG Denoising Benchmark (full)"
echo " Start: $(date)"
echo " Denoisers: all (11 models x 4 noise types)"
echo " Results: $SAVE_DIR"
echo "============================================"

run_task() {
    local TASK=$1 GPU=$2
    local LOG="$PROJ/logs/bench_${TASK}_full_${TIMESTAMP}.log"
    echo "  [$TASK] GPU $GPU → $LOG"
    conda run -n "$CONDA_ENV" python3 -u "$PROJ/run_benchmark_v2.py" \
        --task "$TASK" --protocol A --classifier all \
        --noise_types EOG EMG ECG motion --snr_all \
        --denoisers all \
        --gpu "$GPU" --save_dir "$SAVE_DIR" \
        --seed 42 --no_parallel \
        > "$LOG" 2>&1
    echo "  [$TASK] Done: $(date)"
}

# GPU allocation: one task per GPU, fast tasks share GPU 0
echo ""
echo "Launching: mi_bci(GPU0) | emotion(GPU1) | sleep(GPU2) | epilepsy(GPU3) | erp(GPU0 after mi_bci)"
echo ""

# GPU 0 runs mi_bci then erp sequentially
(run_task "mi_bci" 0; run_task "erp" 0) &
PID1=$!

# GPU 1: emotion
run_task "emotion" 1 &
PID2=$!

# GPU 2: sleep
run_task "sleep" 2 &
PID3=$!

# GPU 3: epilepsy
run_task "epilepsy" 3 &
PID4=$!

echo "PIDs: mi_bci+erp=$PID1 emotion=$PID2 sleep=$PID3 epilepsy=$PID4"
echo ""
echo "Monitor:"
echo "  tail -f logs/bench_mi_bci_full_${TIMESTAMP}.log"
echo "  tail -f logs/bench_emotion_full_${TIMESTAMP}.log"
echo "  watch -n 10 nvidia-smi"

wait $PID1 $PID2 $PID3 $PID4

echo "============================================"
echo " ALL BENCHMARKS COMPLETE: $(date)"
echo " Results: $SAVE_DIR"
echo "============================================"
