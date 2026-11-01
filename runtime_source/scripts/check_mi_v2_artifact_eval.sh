#!/usr/bin/env bash
# Snapshot helper for monitoring the mi_v2 artifact_eval queue. Prints machine-
# readable status: manifest counts, live processes, dispatcher liveness, GPU mem.
# Usage: check_mi_v2_artifact_eval.sh
set -uo pipefail
cd /data2/ylhan2026/09_Benchmark_EEGDenoise

SR=results_mi_v2_artifact_eval
echo "=== manifest_status_counts ==="
find "$SR" -maxdepth 4 -name manifest.json | grep -v queue_ | while read -r m; do
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("status"))' "$m"
done | sort | uniq -c

echo "=== total_manifests ==="
find "$SR" -maxdepth 4 -name manifest.json | grep -v queue_ | wc -l

echo "=== live_runner_tasks ==="
python3 - <<'PY'
import subprocess, re
out = subprocess.check_output(['ps','-eo','args']).decode()
seen=set()
for line in out.splitlines():
    if 'python -u run_mi_v2_artifact_eval.py --task' not in line: continue
    m = re.search(r'--task (\S+) --paradigm (\S+) --(subject|fold) (\S+)', line)
    if m: seen.add(tuple(m.groups()))
for t in sorted(seen): print(*t)
PY

echo "=== dispatchers ==="
ps -eo pid,stat,args | grep -E 'run_mi_v2_artifact_eval_(requeue|cleanup)\.sh|[x]args -P [0-9]' | grep -v grep | sed -E 's#(/data2/ylhan2026/[^ ]*|/data2/ylhan2025[^ ]*)##g; s/  */ /g' | cut -c1-140

echo "=== requeue_pending_incomplete (tasks.tsv lines not complete & not live) ==="
python3 - <<'PY'
import json, subprocess, re, os
SR='results_mi_v2_artifact_eval'
tasks=[]
with open(f'{SR}/queue_requeue/tasks.tsv') as f:
    for ln in f:
        p=ln.rstrip('\n').split('\t')
        if len(p)==3: tasks.append(tuple(p))
live=set()
out=subprocess.check_output(['ps','-eo','args']).decode()
for line in out.splitlines():
    m=re.search(r'--task (\S+) --paradigm (\S+) --(subject|fold) (\S+)', line)
    if m: live.add(tuple(m.groups()))
for t in sorted(tasks):
    task,parad,split = t
    sn = f'fold_{split}' if parad=='zero_cal' else split
    mp = f'{SR}/{task}/{parad}/{sn}/manifest.json'
    st = 'missing'
    if os.path.exists(mp):
        st = json.load(open(mp)).get('status')
    if st != 'complete' and t not in live:
        print(f'{task} {parad} {split} manifest={st}')
PY

echo "=== gpu_mem ==="
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader
