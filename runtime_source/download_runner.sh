#!/bin/bash
# Robust parallel downloader with job control
# Usage: bash download_runner.sh <download_map.txt> <max_jobs>
set -e

MAP_FILE="$1"
MAX_JOBS="${2:-6}"

if [ ! -f "$MAP_FILE" ]; then
    echo "Error: $MAP_FILE not found"
    exit 1
fi

TOTAL=$(wc -l < "$MAP_FILE")
echo "=== Download: $(basename $(dirname $(dirname $MAP_FILE)))/$(basename $(dirname $MAP_FILE)) ==="
echo "Total: $TOTAL | Workers: $MAX_JOBS | $(date)"

# Stats
SUCCESS=0
FAILED=0
SKIPPED=0

# Process each line
while IFS=$'\t' read -r url path; do
    # Skip if already downloaded
    if [ -f "$path" ] && [ "$(stat -c%s "$path" 2>/dev/null || echo 0)" -gt 1024 ]; then
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    # Wait if too many jobs
    while [ "$(jobs -r | wc -l)" -ge "$MAX_JOBS" ]; do
        sleep 0.5
    done

    # Launch download in background
    (
        mkdir -p "$(dirname "$path")"
        if wget -q --timeout=90 --tries=2 -O "${path}.tmp" "$url" 2>/dev/null; then
            mv "${path}.tmp" "$path"
            echo "OK $(basename "$(dirname "$path")")/$(basename "$path")"
        else
            rm -f "${path}.tmp"
            echo "FAIL $(basename "$(dirname "$path")")/$(basename "$path")"
        fi
    ) &
done < "$MAP_FILE"

# Wait for remaining jobs
wait

# Final summary
SUCCESS=0; FAILED=0
while IFS=$'\t' read -r url path; do
    if [ -f "$path" ] && [ "$(stat -c%s "$path" 2>/dev/null || echo 0)" -gt 1024 ]; then
        SUCCESS=$((SUCCESS + 1))
    else
        FAILED=$((FAILED + 1))
    fi
done < "$MAP_FILE"

echo "=== Done: Success=$SUCCESS Failed=$FAILED Skipped=$SKIPPED | $(date) ==="
du -sh "$(dirname $(dirname $MAP_FILE))" 2>/dev/null
