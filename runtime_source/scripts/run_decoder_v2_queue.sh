#!/usr/bin/env bash
# Decoder v2 queue with dynamic GPU placement.
# Each task picks the most-free GPU at launch time (min 3500 MiB free),
# so idle cards absorb more work instead of a fixed round-robin.
set -uo pipefail
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
stage="${1:-bcic}"
workers="${2:-10}"
min_free_mib="${3:-3500}"

if [[ "$stage" == "bcic" ]]; then
  save_root="$project_root/results_decoder_v2_bcic"
else
  save_root="$project_root/results_decoder_v2_sm20"
fi
queue_dir="$save_root/queue"
mkdir -p "$queue_dir/state" "$queue_dir/logs"

mi_subjects=(A01 A02 A03 A04 A05 A06 A07 A08 A09)
openbmi_subjects=($(seq -f 'S%02g' 1 54))
seeds=(42 43 44)

task_file="$queue_dir/tasks.tsv"
: > "$task_file"
emit() { printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" >> "$task_file"; }

if [[ "$stage" == "bcic" ]]; then
  for clf in EEGNetRef IFNet; do
    for fold in 0 1 2 3 4 5 6 7 8; do
      emit mi_bci zero_cal "$clf" "$fold" ""
    done
    for s in "${mi_subjects[@]}"; do
      for seed in "${seeds[@]}"; do
        emit mi_bci cross_session "$clf" "$s $seed" ""
      done
    done
  done
else
  sm20_cache="$project_root/prepared_cache_v4/openbmi_mi/sm20_m5_0db_cache_v1"
  sm20_cs_cache="$project_root/prepared_cache_clean_cross_session_sm20"
  for clf in EEGNetRef IFNet; do
    for fold in 0 1 2 3 4; do
      emit openbmi_mi zero_cal "$clf" "$fold" "$sm20_cache"
    done
    for s in "${openbmi_subjects[@]}"; do
      for seed in "${seeds[@]}"; do
        emit openbmi_mi cross_session "$clf" "$s $seed" "$sm20_cs_cache"
      done
    done
  done
fi
total=$(wc -l < "$task_file")
echo "stage=$stage total_tasks=$total workers=$workers"

pick_gpu() {
  local best=-1 best_free=0 free
  for g in 0 1 2 3; do
    free=$(nvidia-smi --id="$g" --query-gpu=memory.free \
      --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    [[ -n "$free" ]] || continue
    if (( free > best_free )); then best_free=$free; best=$g; fi
  done
  if (( best < 0 )) || (( best_free < min_free_mib )); then
    echo -1
  else
    echo "$best"
  fi
}

run_task() {
  local task="$1" protocol="$2" clf="$3" arg="$4" cache="$5"
  local state manifest extra=()
  [[ -n "$cache" ]] && extra+=(--cache-dir "$cache")
  if [[ "$protocol" == "zero_cal" ]]; then
    manifest="$save_root/$task/fold_${arg}/$clf/manifest.json"
    state="$queue_dir/state/${task}_fold${arg}_${clf}.state"
  else
    local subj seed
    subj=$(echo "$arg" | cut -d' ' -f1)
    seed=$(echo "$arg" | cut -d' ' -f2)
    manifest="$save_root/$task/$subj/$clf/seed_${seed}/manifest.json"
    state="$queue_dir/state/${task}_${subj}_${clf}_seed${seed}.state"
  fi
  if [[ -f "$manifest" ]] && python -c \
      'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("status")=="complete" else 1)' \
      "$manifest"; then
    printf 'status=complete\n' > "$state"
    return 0
  fi
  local gpu=""
  for _ in $(seq 1 60); do
    gpu=$(pick_gpu)
    if [[ "$gpu" != "-1" ]]; then break; fi
    sleep 20
  done
  if [[ "$gpu" == "-1" ]]; then
    printf 'status=failed stage=gpu_wait\n' > "$state"
    return 1
  fi
  printf 'status=running gpu=%s started_at=%s\n' "$gpu" "$(date -Is)" > "$state"
  if [[ "$protocol" == "zero_cal" ]]; then
    if CUDA_VISIBLE_DEVICES="$gpu" python -u run_decoder_v2.py \
        --protocol zero_cal --task "$task" --fold "$arg" \
        --classifier "$clf" --gpu 0 --save-dir "$save_root" "${extra[@]}"; then
      printf 'status=complete finished_at=%s\n' "$(date -Is)" > "$state"
      return 0
    fi
  else
    local subj seed
    subj=$(echo "$arg" | cut -d' ' -f1)
    seed=$(echo "$arg" | cut -d' ' -f2)
    if CUDA_VISIBLE_DEVICES="$gpu" python -u run_decoder_v2.py \
        --protocol cross_session --task "$task" --subject "$subj" \
        --model-seed "$seed" --classifier "$clf" --gpu 0 \
        --save-dir "$save_root" "${extra[@]}"; then
      printf 'status=complete finished_at=%s\n' "$(date -Is)" > "$state"
      return 0
    fi
  fi
  printf 'status=failed\n' > "$state"
  return 1
}
export -f run_task pick_gpu
export save_root queue_dir min_free_mib

cat "$task_file" | while IFS=$'\t' read -r task protocol clf arg cache; do
  echo "$task|$protocol|$clf|$arg|$cache"
done | xargs -P "$workers" -n 1 -I{} bash -c '
  line="{}"
  IFS="|" read -r task protocol clf arg cache <<< "$line"
  run_task "$task" "$protocol" "$clf" "$arg" "$cache" \
    >> "$queue_dir/logs/$(echo $task $protocol $clf $arg | tr " " "_").log" 2>&1
'
echo "$(date -Is) queue_complete stage=$stage"
