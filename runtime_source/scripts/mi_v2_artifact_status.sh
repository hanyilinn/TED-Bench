#!/usr/bin/env bash
set -uo pipefail

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"

root="${1:-results_mi_v2_artifact_eval}"

echo "screen:"
screen -ls 2>/dev/null | sed -n '1,5p' || true
echo
echo "gpu:"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.free,memory.total \
  --format=csv,noheader,nounits
echo
echo "queue states:"
python - "$root" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
for name in ("queue", "queue_extra"):
    state_dir = root / name / "state"
    counter = Counter()
    for path in state_dir.glob("*.state"):
        text = path.read_text().strip().split()
        status = "unknown"
        for item in text:
            if item.startswith("status="):
                status = item.split("=", 1)[1]
                break
        counter[status] += 1
    if state_dir.exists():
        print(name, dict(counter))

manifests = sorted(root.glob("*/*/*/manifest.json"))
manifest_counter = Counter()
condition_counts = Counter()
for path in manifests:
    data = json.load(open(path))
    status = data.get("status", "unknown")
    manifest_counter[status] += 1
    key = "/".join(path.parts[-4:-1])
    condition_counts[key] = len(data.get("conditions", {}))
print("manifests", dict(manifest_counter), f"total={len(manifests)}")
for key, count in condition_counts.most_common(12):
    print(f"{key}: conditions={count}/12")
PY
echo
echo "recent logs:"
find "$root/queue/logs" "$root/queue_extra/logs" -type f -printf "%TY-%Tm-%Td %TH:%TM %p\n" 2>/dev/null \
  | sort | tail -12
