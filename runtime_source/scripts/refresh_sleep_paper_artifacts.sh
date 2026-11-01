#!/usr/bin/env bash
# Regenerate every sleep paper artifact on top of the *complete* grid.
#
# Why this exists.  The sleep branch already had the full MI-style presentation
# layer (significance, main table, 6 figures), and every file in it had been
# rendered -- but all of it was rendered on 09-11 and 09-14 09:04, i.e. before
# cross_night Phase 2 finished at 20:12 on 09-14.  The staged freshness is not
# uniform, which is what makes this worth driving from one place:
#
#   analyze_sleep_artifact_eval.py     22:01 09-14  complete grid  (up to date)
#   tug_cgr_long.csv 68,760 rows                 complete grid  (up to date)
#   paper_significance_sleep.py        08:58 09-14  STALE (pre cross_night P2)
#   paper_main_table_sleep.py          09:01 09-14  STALE (pre cross_night P2)
#   analysis_sleep_replay/oracle       16:40 09-11  STALE -- and this one predates
#       even the cross_night *frozen* grid (09-13 00:13), because it reads
#       SOURCE_ROOT=results_sleep_artifact_eval_v1 as well as REPLAY_ROOT
#   n3_probe / band_probe              09-11       replay-corpus only, and that
#       corpus was complete on 09-11 (191/191 splits incl. 150 cross_night), so
#       these are re-run for consistency of one pass, not because they changed
#   paper_figures_sleep/out/*.png/svg  09:04 09-14  STALE (read the above)
#
# Order matters and is the order run_all_paper.sh documents: the figures read the
# CSVs, not the result tree.  CPU-only; it runs alongside the AttnSleep tuning arm
# without touching the GPU, and the analysis dir it writes is not the arm root.
set -uo pipefail
project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
python="/home/ylhan/.conda/envs/ylhan/bin/python"
log="$project_root/queue_sleep_chain/paper_refresh_2026-09-14.log"
mkdir -p "$(dirname "$log")"

logline() { echo "$(date -Is) $*" | tee -a "$log"; }

stage() {
  local name="$1"; shift
  logline "stage [$name] start: $*"
  local t0=$SECONDS
  "$@" >> "$log" 2>&1
  local rc=$?
  logline "stage [$name] exit rc=$rc in $((SECONDS - t0))s"
  return $rc
}

export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
logline "sleep paper artifact refresh started (pid $$) on the complete 68,760-cell grid"

stage significance  "$python" analysis_sleep_artifact_eval/paper_significance_sleep.py
stage main_table    "$python" analysis_sleep_artifact_eval/paper_main_table_sleep.py
stage oracle        "$python" analysis_sleep_replay/analyze_sleep_oracle.py
stage n3_probe      "$python" analysis_sleep_replay/analyze_sleep_n3_probe.py
stage band_probe    "$python" scripts/dev_sleep_band_probe.py
stage figures       bash analysis_sleep_artifact_eval/paper_figures_sleep/run_all_paper.sh
# The table layer reads the CSVs the stages above just wrote, so it must run
# after them -- it typesets, it does not recompute (see paper_tables_sleep.py).
stage tables        "$python" analysis_sleep_artifact_eval/paper_tables_sleep.py
# Last, and only if everything else produced: check that the numbers the figures
# plot are the numbers the tables report.  fig1 and fig2 both spent a day
# silently averaging three protocols into one number, and the reason it took a
# hand-read of a PNG to notice is that nothing ever compared the two layers.
stage verify        "$python" analysis_sleep_artifact_eval/paper_figures_sleep/verify_figures_vs_tables.py

logline "refresh done -- authoritative outputs:"
logline "  analysis_sleep_artifact_eval/paper_stats_sleep/"
logline "  analysis_sleep_artifact_eval/paper_figures_sleep/out/ (figures + table{1..6}.{md,tex})"
logline "  analysis_sleep_replay/{oracle_summary.csv,n3_probe_by_denoiser.csv,band_probe.csv}"
ls -l --time-style=+%m-%d_%H:%M "$project_root"/analysis_sleep_artifact_eval/paper_figures_sleep/out/*.png 2>/dev/null | tee -a "$log"
