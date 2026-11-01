#!/usr/bin/env bash
set -u

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise

echo '[project-root]'
find "$ROOT" -maxdepth 2 -type d -printf '%T@ %TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort -nr | head -80

echo '[tsception-deepconv-files]'
find "$ROOT" -type f \( -iname '*tsception*' -o -iname '*deepconv*' -o -iname '*deep_conv*' \) -printf '%T@ %TY-%Tm-%Td %TH:%TM %s %p\n' 2>/dev/null | sort -nr | head -250

echo '[emotion-waveform-keywords]'
grep -RIl --exclude-dir=.git --include='*.py' --include='*.sh' --include='*.json' -e 'TSception' -e 'DeepConvNet' -e 'deepconvnet' "$ROOT/emotion_libeer" "$ROOT/experiments" 2>/dev/null | head -250

echo '[emotion-libeer-top]'
find "$ROOT/emotion_libeer" -maxdepth 3 -type f -printf '%T@ %TY-%Tm-%Td %TH:%TM %s %p\n' 2>/dev/null | sort -nr | head -250

echo '[gpu]'
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu --format=csv,noheader

echo '[gpu-processes]'
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader

echo '[python-envs]'
for py in /data2/ylhan2026/09_Benchmark_EEGDenoise/.venv/bin/python /home/ylhan/miniconda3/envs/*/bin/python; do
  if [ -x "$py" ]; then
    "$py" -c 'import sys; print(sys.executable, sys.version.split()[0])' 2>/dev/null
  fi
done
