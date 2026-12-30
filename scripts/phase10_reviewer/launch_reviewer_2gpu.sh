#!/usr/bin/env bash
TED_SOURCE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TED_SOURCE"
# Run from the deployed MTB-EEG checkout. Each stage waits for both GPUs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
root="$PWD"
review=scripts/phase10_reviewer
phase9=scripts/phase9_snr10_v21
runs="$root/runs/phase9_snr10_v21"
out="$root/leaderboard/phase10_reviewer"
mkdir -p "$root/logs/phase10_reviewer" "$out"
if [[ ${1:-} != --worker ]]; then
    log="$root/logs/phase10_reviewer/$(date +%Y%m%d-%H%M%S)-$$"
    mkdir -p "$log"
    nohup bash "$review/launch_reviewer_2gpu.sh" --worker "$log" >"$log/driver.log" 2>&1 </dev/null &
    echo "Started reviewer driver PID $!, log $log/driver.log"
    exit 0
fi
log=$2
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
ddim=(--ddim-steps 25 --ddim-eta 1.0 --ddim-k-avg 2)
ft=track2_ft_snr10_cleanreg
zs=track1_zs_snr10
blind=track1b_blind_snr10
fast=SimpleCNN,ResCNN,EEGDnet,EEGIFNet,CT_DCENet,DuoCL,GCTNet,EEGDiR
other=STAND_Net,BandRouteNet,DenoFlow_1D,Diff_ADN,MTGNet
models13="$fast,$other"

pair() {
    local stage=$1 a b rc=0
    echo "Starting $stage"
    "$stage" 0 >"$log/${stage}_gpu0.log" 2>&1 & a=$!
    "$stage" 1 >"$log/${stage}_gpu1.log" 2>&1 & b=$!
    wait "$a" || rc=$?
    wait "$b" || rc=$?
    if (( rc != 0 )); then
        echo "$stage failed; see $log" >&2
        return "$rc"
    fi
}

run() {
    local gpu=$1 task=$2
    shift 2
    local runner=("$phase9/run_snr10_benchmark.py" --task "$task")
    if [[ $task == openbmi ]]; then runner=("$phase9/run_openbmi_snr10.py"); fi
    python3 "${runner[@]}" --gpu "$gpu" --mtb-root "$root" --out-dir "$runs" "${ddim[@]}" "$@"
}

select_source() {
    local models="$fast,EEGDfus"
    if [[ $1 == 1 ]]; then models="$other"; fi
    python3 "$review/select_blind_ckpt.py" --gpu "$1" --models "$models" --out-dir "$out/source_gpu$1"
}

sleep_classical() {
    local model=BandpassNotch
    if [[ $1 == 1 ]]; then model=WaveletBayes; fi
    run "$1" sleep --track classical --models "$model" --run-tag classical_snr10_sleepcal100 --sleep-snr-calib decoder100
}

sleep_ft() {
    local models="$fast,DenoFlow_MC"
    if [[ $1 == 1 ]]; then models="$other"; fi
    run "$1" sleep --track finetuned --models "$models" --run-tag "${ft}_sleepcal100" \
        --sleep-snr-calib decoder100 --ckpt-run-tag "$ft"
}

sleep_diffusion() {
    local folds=fold_01,fold_03,fold_05
    if [[ $1 == 1 ]]; then folds=fold_02,fold_04; fi
    run "$1" sleep --track finetuned --models EEGDfus --run-tag "${ft}_sleepcal100" \
        --sleep-snr-calib decoder100 --ckpt-run-tag "$ft" --folds "$folds"
}

# Give each GPU disjoint subjects/folds for every model, including the expensive sampler.
grid() {
    local gpu=$1 task size prefix split sub models=$2 tag=$3
    shift 3
    for task in mi openbmi sleep emotion ssvep; do
        local partition=()
        case "$task" in
            mi|openbmi)
                size=9; prefix=A
                if [[ $task == openbmi ]]; then size=54; prefix=S; fi
                split=""
                for ((sub=gpu+1;sub<=size;sub+=2)); do
                    printf -v split '%s%s%02d,' "$split" "$prefix" "$sub"
                done
                partition=(--subjects "${split%,}") ;;
            sleep)
                split=fold_01,fold_03,fold_05
                if [[ $gpu == 1 ]]; then split=fold_02,fold_04; fi
                partition=(--folds "$split") ;;
            emotion)
                split=1,3
                if [[ $gpu == 1 ]]; then split=0,2,4; fi
                partition=(--deap-folds "$split") ;;
            ssvep)
                split=$(python3 - "$root" "$gpu" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "scripts/phase3"))
from ssvep_metrics_utils import list_ssvep_subjects
subjects = list_ssvep_subjects(Path("the benchmark"), "ssvep_bench")
assert len(subjects) == 35, subjects
print(",".join(subjects[int(sys.argv[2])::2]))
PY
)
                partition=(--subjects "$split") ;;
        esac
        run "$gpu" "$task" --track zeroshot --models "$models" --run-tag "$tag" "${partition[@]}" "$@"
    done
}

clean_grid() {
    local art
    for art in EOG EMG ECG motion; do
        grid "$1" "$models13,EEGDfus" "${zs}_clean_${art}" --clean-only --zs-fixed-ckpt "$art"
    done
}

blind_grid() {
    grid "$1" "$models13" "$blind" --zs-fixed-ckpt-json "$out/blind_ckpt_selection.json"
}

CUDA_VISIBLE_DEVICES="" python3 "$review/audit_effective_snr.py" --mtb-root "$root" --out-dir "$out" >"$log/audit.log" 2>&1
pair select_source
python3 - "$out" <<'PY'
import csv
import json
import sys
from pathlib import Path
out = Path(sys.argv[1])
selection, matrix = {}, []
for gpu in range(2):
    part = out / f"source_gpu{gpu}"
    choices = json.loads((part / "blind_ckpt_selection.json").read_text())
    assert choices.keys().isdisjoint(selection)
    selection.update(choices)
    with (part / "blind_ckpt_matrix.csv").open(newline="") as f:
        matrix.extend(csv.DictReader(f))
assert len(selection) == 14 and len(matrix) == 14 * 16
with (out / "blind_ckpt_matrix.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, matrix[0])
    w.writeheader()
    w.writerows(matrix)
(out / "blind_ckpt_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
PY
pair sleep_classical
pair sleep_ft
pair sleep_diffusion
pair clean_grid
pair blind_grid
python3 "$review/summarize_reviewer_runs.py" --run-root "$runs" --out-dir "$out"
echo "Reviewer outputs complete in $out"
