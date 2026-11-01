#!/bin/bash
# Download EEG datasets from PhysioNet for the Task-Oriented Denoising Benchmark
set -e

BASE_URL="https://physionet.org/files"
DATA_DIR="/data2/ylhan2026/09_Benchmark_EEGDenoise/data"

echo "============================================"
echo " EEG Denoising Benchmark - Dataset Download"
echo " Start: $(date)"
echo "============================================"

# ---- Download helper ----
download_file() {
    local url="$1"
    local output="$2"
    mkdir -p "$(dirname "$output")"
    if [ -f "$output" ] && [ -s "$output" ]; then
        echo "  [SKIP] Already exists: $output"
        return 0
    fi
    wget -q --show-progress --timeout=30 -O "$output" "$url" && echo "  [OK] $output" || echo "  [FAIL] $output"
}

# =============================================
# 1. Sleep-EDFx (Sleep Staging)
# =============================================
echo ""
echo "===== [1/3] Sleep-EDFx: Sleep Cassette ====="

SLEEP_DIR="${DATA_DIR}/sleep/sleep-edfx"
CASSETTE_DIR="${SLEEP_DIR}/sleep-cassette"

# Fetch file listing and download all EDFs
echo "  Fetching file list..."
CASSETTE_FILES=$(curl -sL --max-time 30 "${BASE_URL}/sleep-edfx/1.0.0/sleep-cassette/" | grep -oP '(?<=href=")[^"]+\.edf' | sort -u)

CASSETTE_COUNT=$(echo "$CASSETTE_FILES" | wc -l)
echo "  Found ${CASSETTE_COUNT} EDF files to download"

CURRENT=0
for f in $CASSETTE_FILES; do
    CURRENT=$((CURRENT + 1))
    echo "  [${CURRENT}/${CASSETTE_COUNT}] $f"
    download_file "${BASE_URL}/sleep-edfx/1.0.0/sleep-cassette/${f}" "${CASSETTE_DIR}/${f}"
done

echo "  Sleep cassette: ${CURRENT} files downloaded"

echo ""
echo "===== [1/3] Sleep-EDFx: Sleep Telemetry ====="
TELEM_DIR="${SLEEP_DIR}/sleep-telemetry"

echo "  Fetching file list..."
TELEM_FILES=$(curl -sL --max-time 30 "${BASE_URL}/sleep-edfx/1.0.0/sleep-telemetry/" | grep -oP '(?<=href=")[^"]+\.edf' | sort -u)

TELEM_COUNT=$(echo "$TELEM_FILES" | wc -l)
echo "  Found ${TELEM_COUNT} EDF files to download"

CURRENT=0
for f in $TELEM_FILES; do
    CURRENT=$((CURRENT + 1))
    echo "  [${CURRENT}/${TELEM_COUNT}] $f"
    download_file "${BASE_URL}/sleep-edfx/1.0.0/sleep-telemetry/${f}" "${TELEM_DIR}/${f}"
done

echo "  Sleep telemetry: ${CURRENT} files downloaded"

# =============================================
# 2. CHB-MIT (Epilepsy)
# =============================================
echo ""
echo "===== [2/3] CHB-MIT: Epilepsy EEG ====="

CHBMIT_DIR="${DATA_DIR}/epilepsy/chbmit"

# Get RECORDS file for complete file list
echo "  Fetching RECORDS file..."
RECORDS=$(curl -sL --max-time 30 "${BASE_URL}/chbmit/1.0.0/RECORDS")

TOTAL_FILES=$(echo "$RECORDS" | wc -l)
echo "  Total ${TOTAL_FILES} EDF files across 24 subjects"

CURRENT=0
for f in $RECORDS; do
    CURRENT=$((CURRENT + 1))
    echo "  [${CURRENT}/${TOTAL_FILES}] $f"
    download_file "${BASE_URL}/chbmit/1.0.0/${f}" "${CHBMIT_DIR}/${f}"
done

echo "  CHB-MIT: ${CURRENT} files downloaded"

# Also download metadata
echo "  Downloading metadata..."
download_file "${BASE_URL}/chbmit/1.0.0/RECORDS-WITH-SEIZURES" "${CHBMIT_DIR}/RECORDS-WITH-SEIZURES"
download_file "${BASE_URL}/chbmit/1.0.0/SUBJECT-INFO" "${CHBMIT_DIR}/SUBJECT-INFO"
download_file "${BASE_URL}/chbmit/1.0.0/RECORDS" "${CHBMIT_DIR}/RECORDS"

# =============================================
# 3. ERPBci (ERP / P300)
# =============================================
echo ""
echo "===== [3/3] ERPBci: ERP-based BCI ====="

ERP_DIR="${DATA_DIR}/erp/erpbci"

echo "  Fetching RECORDS file..."
ERP_RECORDS=$(curl -sL --max-time 30 "${BASE_URL}/erpbci/1.0.0/RECORDS")
TOTAL_ERP=$(echo "$ERP_RECORDS" | wc -l)
echo "  Total ${TOTAL_ERP} EDF files across 12 subjects"

CURRENT=0
for f in $ERP_RECORDS; do
    CURRENT=$((CURRENT + 1))
    echo "  [${CURRENT}/${TOTAL_ERP}] $f"
    download_file "${BASE_URL}/erpbci/1.0.0/${f}" "${ERP_DIR}/${f}"
done

echo "  ERPBci: ${CURRENT} files downloaded"

# Download metadata
download_file "${BASE_URL}/erpbci/1.0.0/RECORDS" "${ERP_DIR}/RECORDS"
download_file "${BASE_URL}/erpbci/1.0.0/README" "${ERP_DIR}/README"

echo ""
echo "============================================"
echo " Download Complete: $(date)"
echo "============================================"
echo ""
echo "Summary:"
echo "  Sleep-EDFx: ${SLEEP_DIR}/"
du -sh "${SLEEP_DIR}" 2>/dev/null || echo "  (size pending)"
echo "  CHB-MIT: ${CHBMIT_DIR}/"
du -sh "${CHBMIT_DIR}" 2>/dev/null || echo "  (size pending)"
echo "  ERPBci: ${ERP_DIR}/"
du -sh "${ERP_DIR}" 2>/dev/null || echo "  (size pending)"
