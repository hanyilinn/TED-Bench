#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/data2/ylhan2026/09_Benchmark_EEGDenoise"
CONDA_BIN="/usr/local/anaconda3/bin/conda"
RUN_TAG="${RUN_TAG:-20260805}"
SAVE_DIR="${PROJECT_DIR}/results/openbmi_mi_full_${RUN_TAG}"
LOG_DIR="${PROJECT_DIR}/logs"

cd "${PROJECT_DIR}"
mkdir -p "${SAVE_DIR}" "${LOG_DIR}"

if pgrep -f -- "run_benchmark_v2.py --task openbmi_mi" >/dev/null; then
    echo "An OpenBMI MI benchmark is already running; refusing to duplicate it." >&2
    exit 1
fi

COMMON_ARGS=(
    --task openbmi_mi
    --protocol A
    --noise_types EOG EMG ECG motion
    --snr_all
    --denoisers all
    --seed 42
    --no_parallel
    --save_dir "${SAVE_DIR}"
)

GPU1_LOG="${LOG_DIR}/openbmi_mi_csp_eegnet_${RUN_TAG}.log"
GPU3_LOG="${LOG_DIR}/openbmi_mi_deep_fbc_${RUN_TAG}.log"

nohup setsid env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "${CONDA_BIN}" run --no-capture-output -n ylhan python3 -u run_benchmark_v2.py \
    "${COMMON_ARGS[@]}" --gpu 1 --classifier CSP_LDA EEGNetRef \
    --run_id "openbmi_mi_csp_eegnet_${RUN_TAG}" \
    >"${GPU1_LOG}" 2>&1 < /dev/null &
GPU1_PID=$!

nohup setsid env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "${CONDA_BIN}" run --no-capture-output -n ylhan python3 -u run_benchmark_v2.py \
    "${COMMON_ARGS[@]}" --gpu 3 --classifier DeepConvNet FBCNet \
    --run_id "openbmi_mi_deep_fbc_${RUN_TAG}" \
    >"${GPU3_LOG}" 2>&1 < /dev/null &
GPU3_PID=$!

printf '%s\n' "${GPU1_PID}" > "${LOG_DIR}/openbmi_mi_gpu1_${RUN_TAG}.pid"
printf '%s\n' "${GPU3_PID}" > "${LOG_DIR}/openbmi_mi_gpu3_${RUN_TAG}.pid"

echo "OpenBMI MI benchmark launched"
echo "  GPU 1 PID ${GPU1_PID}: CSP_LDA, EEGNetRef"
echo "  GPU 3 PID ${GPU3_PID}: DeepConvNet, FBCNet"
echo "  Results: ${SAVE_DIR}"
echo "  Logs: ${GPU1_LOG}"
echo "        ${GPU3_LOG}"
