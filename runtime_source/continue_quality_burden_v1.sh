#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 5 ]]; then
  echo "usage: $0 PID_MI PID_SEED PID_SEEDIV PID_SLEEPEDF PID_MASS" >&2
  exit 2
fi

cd /data2/ylhan2026/09_Benchmark_EEGDenoise
log=logs/quality_burden_v1_merge_queue.log
printf '[%s] waiting for shards: %s\n' "$(date '+%F %T')" "$*" >> "$log"
for pid in "$@"; do
  while kill -0 "$pid" 2>/dev/null; do sleep 20; done
done

for dataset in openbmi_mi seed_emotion seediv_emotion sleepedf78_sleep mass_ss3_sleep; do
  test -s "analysis_quality_burden_v1_20260917/$dataset/audit_manifest.json"
done
printf '[%s] all shards verified; merging\n' "$(date '+%F %T')" >> "$log"
python3 -u merge_quality_burden_v1.py \
  --root analysis_quality_burden_v1_20260917 \
  --protocol first_principles_quality_audit_v1_protocol.json \
  --out-dir analysis_quality_burden_v1_20260917/merged \
  >> "$log" 2>&1
printf '[%s] merge complete\n' "$(date '+%F %T')" >> "$log"
