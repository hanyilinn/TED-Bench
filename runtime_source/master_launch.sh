#!/bin/bash
# Leakage-safe benchmark launcher. Task-global fine-tuning is intentionally
# excluded because it would train denoisers on held-out benchmark subjects.
set -euo pipefail

PROJ_DIR="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$PROJ_DIR"
exec bash "$PROJ_DIR/launch_benchmark_only.sh"
