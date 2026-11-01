#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
ENV=$EXP/env_py311
mkdir -p "$EXP/logs"

if [[ ! -x "$ENV/bin/python" ]]; then
  conda create --prefix "$ENV" python=3.11 pip --yes
fi
"$ENV/bin/python" -m pip install 'zarr>=3,<4' 's3fs>=2024.6' 'numpy>=1.26,<3' 'scipy>=1.12'
"$ENV/bin/python" -c 'import numpy, scipy, s3fs, zarr; print("Zarr preprocessing environment:", numpy.__version__, scipy.__version__, s3fs.__version__, zarr.__version__)'
touch "$EXP/ZARR_ENV_READY"
