#!/usr/bin/env bash
set -euo pipefail
cd /data2/ylhan2026/09_Benchmark_EEGDenoise
controller_pid="$1"
log=logs/sleep_domain_adaptation_v1_eval_queue.log
printf '[%s] waiting for training controller PID=%s\n' "$(date '+%F %T')" "$controller_pid" >> "$log"
while kill -0 "$controller_pid" 2>/dev/null; do sleep 15; done
test -s sleep_domain_adaptation_v1/train_domainall_v1.json
test -s sleep_domain_adaptation_v1/train_domainquality_v1.json
printf '[%s] training verified; validation signal readout starts on GPU1\n' "$(date '+%F %T')" >> "$log"
CUDA_VISIBLE_DEVICES=1 python3 -u eval_sleep_domain_adaptation_v1.py \
  --project /data2/ylhan2026/09_Benchmark_EEGDenoise \
  --protocol sleep_domain_adaptation_v1_protocol.json \
  --analysis-plan sleep_domain_adaptation_v1_analysis_plan.json \
  --corpus-dir sleep_domain_adaptation_v1 \
  --out sleep_domain_adaptation_v1/validation_signal_rows.csv --device cuda:0 >> "$log" 2>&1
python3 -u analyze_sleep_domain_adaptation_v1.py \
  --project /data2/ylhan2026/09_Benchmark_EEGDenoise \
  --csv sleep_domain_adaptation_v1/validation_signal_rows.csv \
  --analysis-plan sleep_domain_adaptation_v1_analysis_plan.json \
  --out sleep_domain_adaptation_v1/validation_gate_decision.json >> "$log" 2>&1
printf '[%s] validation gate analysis complete\n' "$(date '+%F %T')" >> "$log"
