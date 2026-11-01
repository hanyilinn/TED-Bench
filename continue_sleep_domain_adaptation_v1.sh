#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 1 ]]; then
  echo "usage: $0 BUILDER_PID" >&2
  exit 2
fi

cd /data2/ylhan2026/09_Benchmark_EEGDenoise
builder_pid="$1"
queue_log=logs/sleep_domain_adaptation_v1_queue.log
printf '[%s] waiting for corpus builder PID=%s\n' "$(date '+%F %T')" "$builder_pid" >> "$queue_log"
while kill -0 "$builder_pid" 2>/dev/null; do sleep 15; done
test -s sleep_domain_adaptation_v1/corpus.npz
test -s sleep_domain_adaptation_v1/manifest.json
python3 - <<'PY'
import json
from pathlib import Path
m=json.loads(Path('sleep_domain_adaptation_v1/manifest.json').read_text())
assert m['shapes']['all'] == [8000,1,512], m['shapes']
assert m['shapes']['quality'] == [8000,1,512], m['shapes']
assert m['shapes']['val'] == [2050,1,512], m['shapes']
assert m['stage_counts']['all'] == [1600]*5
assert m['stage_counts']['quality'] == [1600]*5
assert m['stage_counts']['val'] == [410]*5
print('[sleep-queue] corpus contract verified')
PY
printf '[%s] corpus verified; launching all-target on GPU1 and quality-filtered on GPU2\n' "$(date '+%F %T')" >> "$queue_log"

CUDA_VISIBLE_DEVICES=1 python3 -u train_sleep_domain_adaptation_v1.py \
  --project /data2/ylhan2026/09_Benchmark_EEGDenoise \
  --protocol sleep_domain_adaptation_v1_protocol.json \
  --corpus-dir sleep_domain_adaptation_v1 \
  --arm all --tag domainall_v1 --device cuda:0 \
  > logs/sleep_domain_adaptation_v1_all_gpu1.log 2>&1 &
pid_all=$!
CUDA_VISIBLE_DEVICES=2 python3 -u train_sleep_domain_adaptation_v1.py \
  --project /data2/ylhan2026/09_Benchmark_EEGDenoise \
  --protocol sleep_domain_adaptation_v1_protocol.json \
  --corpus-dir sleep_domain_adaptation_v1 \
  --arm quality --tag domainquality_v1 --device cuda:0 \
  > logs/sleep_domain_adaptation_v1_quality_gpu2.log 2>&1 &
pid_quality=$!
printf '[%s] all PID=%s; quality PID=%s\n' "$(date '+%F %T')" "$pid_all" "$pid_quality" >> "$queue_log"

wait "$pid_all"
wait "$pid_quality"
test -s sleep_domain_adaptation_v1/train_domainall_v1.json
test -s sleep_domain_adaptation_v1/train_domainquality_v1.json
printf '[%s] both sleep adaptation arms complete\n' "$(date '+%F %T')" >> "$queue_log"
