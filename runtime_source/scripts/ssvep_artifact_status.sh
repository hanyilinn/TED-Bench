#!/usr/bin/env bash
# Status for the SSVEP artifact-eval Phase-1 run: per-window manifest counts +
# queue states + recent logs.
set -uo pipefail

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"

queue_dir="${1:-$project_root/queue_ssvep_artifact_eval}"
result_base="${RESULT_BASE:-$project_root}"

echo "screen:"
screen -ls 2>/dev/null | sed -n '1,5p' || true
echo
echo "gpu:"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.free,memory.total \
  --format=csv,noheader,nounits
echo
echo "queue states:"
python - "$queue_dir" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

queue_dir = Path(sys.argv[1])
state_dir = queue_dir / "state"
counter = Counter()
for path in state_dir.glob("*.state"):
    text = path.read_text().strip().split()
    status = "unknown"
    for item in text:
        if item.startswith("status="):
            status = item.split("=", 1)[1]
            break
    counter[status] += 1
print(dict(counter))
PY
echo
echo "per-window manifests (expected bench 35 + beta 70 = 105 per window):"
python - "$result_base" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

base = Path(sys.argv[1])
for window in ("0p5", "1p0", "1p5"):
    root = base / f"results_ssvep_artifact_eval_win{window}"
    counter = Counter()
    cond_missing = 0
    for task in ("ssvep_bench", "ssvep_beta"):
        for subject_dir in (root / task / "cross_block").glob("S*"):
            mp = subject_dir / "manifest.json"
            if not mp.exists():
                counter["no_manifest"] += 1
                continue
            data = json.load(open(mp))
            counter[data.get("status", "unknown")] += 1
            if data.get("status") == "complete" and len(data.get("conditions", {})) < 12:
                cond_missing += 1
    n_complete = counter.get("complete", 0)
    print(f"win{window}: {dict(counter)} complete_with_<12cond={cond_missing} total_expected=105")
PY
echo
echo "recent logs:"
find "$queue_dir/logs" -type f -printf "%TY-%Tm-%Td %TH:%TM %p\n" 2>/dev/null \
  | sort | tail -12
