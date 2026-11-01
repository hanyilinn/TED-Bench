#!/usr/bin/env bash
# A2 over the full informative-part family, for every shared arm, resolved PER
# PART.
#
#   bash a2_shared_full.sh sh8k shd8k                    # SEED (default)
#   bash a2_shared_full.sh --dataset seediv sh8kiv       # SEED-IV
#
# Why this is not a rerun of the pilot
# ------------------------------------
# The existing A2 row for the shared arm (results/signal_quality_ft_shared_sh8k_
# EMGECG.csv) covers 4 parts, EMG and ECG, 0 dB, n=12.  That was enough to see
# the lead -- the ECG checkpoint passes delta through (SNR_improvement -0.012 dB)
# while the EMG one attenuates it by 20.1 dB -- but it cannot test it, because a
# 4-part contrast has no room to regress A1 on A2.  Section 3.13's mechanism is
# a per-part claim ("the parts whose delta survives denoising are the parts
# whose downstream F1 improves"), so A2 has to be per-part to test it.
#
# ONE SHARD PER PART is what makes it per-part.  signal_quality_ft.py writes
# only aggregate rows -- its CSV schema is (dataset, denoiser, noise, snr, band,
# metrics, n) with no part column -- and adding one would change a schema the
# EMG-lambda pilot table was published against.  With a shard per part, each
# shard's aggregate IS that part, and the merge below attaches the part number
# from the script's own list.  n is then the dep split's test trials per part
# (3 on SEED, 4 on SEED-IV), so pooling the shards by unweighted mean over parts
# is exact, not an approximation.
#
# Waves of 4 (2 per GPU) rather than all 30 at once, so two GPUs are not asked
# to interleave 30 contexts.
#
# The unit matches A1's: the same informative parts the readouts use, so no part
# of the correlation is spent aligning two different subsets.  0 dB is kept from
# the pilot for continuity.  The identity probe stays on -- it is the arm's
# operator-intrinsic damage, and section 3.13 already found it runs the WRONG
# way (the arm with more identity damage is the better downstream operator), so
# it belongs in the same table rather than being quietly dropped.
#
# The dataset parameterisation (2026-09-14)
# -----------------------------------------
# This script carried SEED's answers as constants in five places -- the 30-part
# list, the `emotion_seed_shared_<tag>` checkpoint path, the shard filenames, the
# merged output filename, and the expected n of 3 -- making it the eleventh
# instance of the per-dataset-constant family of section 3.17/3.19.  It was NOT
# edited while it ran: bash keeps a byte offset into a script and re-parses from
# it after each command, so rewriting a running script can make it resume
# mid-token.  It finished on 2026-09-12, so the edit was made then.
#
# The two that would have done damage silently are the output paths, not the
# inputs: `rm -f results/a2_shared_s*.csv` plus a fixed merged name means a
# SEED-IV run would have DELETED SEED's 30 shard CSVs and then overwritten
# results/a2_shared_full_sh8k_shd8k.csv, the table section 3.21 reads.  Both now
# carry a dataset suffix (`_seediv`), and SEED's are unchanged.
set -u
HERE=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_libeer/stage1_idea2_ft
CKPT=/data2/ylhan2026/09_Benchmark_EEGDenoise/denoisers/checkpoints_finetuned
ANALYSIS=/data2/ylhan2026/09_Benchmark_EEGDenoise/analysis_emotion_artifact_eval/emotion_mi_parity

usage() { sed -n '2,12p' "$0"; }

DS=seed
TAGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DS="${2:?--dataset needs a value}"; shift 2 ;;
    --dataset=*) DS="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) TAGS+=("$1"); shift ;;
  esac
done
[[ ${#TAGS[@]} -gt 0 ]] || { usage >&2; exit 2; }
case "$DS" in seed|seediv) ;; *) echo "unknown dataset: $DS" >&2; exit 2 ;; esac
cd "$HERE" || exit 1

# Output-tag suffix: empty for SEED so its existing filenames and every number
# already read from them are unchanged; `_<dataset>` otherwise, with the leading
# underscore so `a2_shared_seediv_s*` can never be globbed by `a2_shared_s*`.
DSSUF=$([ "$DS" = seed ] && echo '' || echo "_$DS")
OUTBASE="a2_shared${DSSUF}"

# DERIVED.  The part list was SEED's 30 informative parts written out as a
# literal; the rule lives in informative_parts.py, which asserts it reproduces
# section 3.4's literal for SEED before printing anything.  SEED-IV's set is a
# different 23 parts (24 trials/part, 4 test trials, so its floor differs).
read -r -a PART_LIST <<< "$(python3 "$ANALYSIS/informative_parts.py" \
  --dataset "$DS" --clf DGCNN --print-parts)" || exit 1
[[ ${#PART_LIST[@]} -gt 0 ]] || { echo "[a2f] empty part list for $DS"; exit 1; }

# DERIVED, for the same reason: "expect [3]" is SEED's test-trial count.
NEXP=$(python3 - "$DS" <<'PY'
import json, sys
from collections import Counter
s = json.load(open(f'corpus/{sys.argv[1]}/splits.json'))
print(Counter(len(v['test_trials']) for v in s.values()).most_common(1)[0][0])
PY
)
NOISES="EOG EMG ECG motion"
GPUS=(0 1)
WAVE=4

# A shard CSV is written once, at the end of that shard; the merge refuses a
# partial table, but a stale file from an earlier attempt would be merged as if
# it were this run's.  Clear them -- this dataset's only.
rm -f results/${OUTBASE}_s*.csv

# The barrier must cover EVERY tag scored, not just the first: this is launched
# while a later arm is still training, and a shard that starts before its
# checkpoint exists would score a missing file.
need=$((${#TAGS[@]} * 4))
echo "[a2f] dataset=$DS: ${#PART_LIST[@]} parts, n=$NEXP per cell, tags ${TAGS[*]}"
echo "[a2f] barrier: $need checkpoints under emotion_${DS}_shared_*"
for _ in $(seq 1 720); do
  have=0
  for t in "${TAGS[@]}"; do
    for n in $NOISES; do
      [[ -s "$CKPT/emotion_${DS}_shared_${t}/${n}_EEGDnet_finetuned.pkl" ]] && have=$((have+1))
    done
  done
  [[ "$have" -eq "$need" ]] && break
  sleep 60
done
echo "[a2f] barrier: $have/$need at $(date -Is)"
[[ "$have" -eq "$need" ]] || { echo "[a2f] not ready; stopping"; exit 1; }

echo "[a2f] ${#PART_LIST[@]} single-part shards, waves of $WAVE, tags ${TAGS[*]} at $(date -Is)"
i=0
for sp in "${PART_LIST[@]}"; do
  # Absolute --out: importing LibEER calls os.chdir, so a relative path lands
  # under github_reference/LibEER/LibEER/ (see libeer-chdir-absolute-paths).
  env CUDA_VISIBLE_DEVICES=${GPUS[$(( (i / 2) % 2 ))]} python3 -u signal_quality_ft.py \
    --dataset "$DS" --parts "$sp" --shared --tags "${TAGS[@]}" --denoisers EEGDnet \
    --noise-types $NOISES --snr 0 --window-batch 256 --device cuda:0 \
    --out "$HERE/results/${OUTBASE}_s$((i+1)).csv" \
    > "logs/${OUTBASE}_s$((i+1)).log" 2>&1 &
  echo "[a2f]   s$((i+1)) part $sp -> GPU${GPUS[$(( (i / 2) % 2 ))]} pid $!"
  i=$((i+1))
  if [[ $((i % WAVE)) -eq 0 ]]; then wait; echo "[a2f]   wave done at $(date -Is)"; fi
done
wait
echo "[a2f] shards done at $(date -Is)"

python3 - "$HERE" "$DS" "$OUTBASE" "$NEXP" "${PART_LIST[@]}" -- "${TAGS[@]}" <<'PY'
import csv, sys
from pathlib import Path
a = sys.argv[1:]
here = Path(a[0])
ds, outbase, nexp = a[1], a[2], int(a[3])
k = a.index('--')
parts, tags = [int(p) for p in a[4:k]], a[k+1:]
rows = []
for i, sp in enumerate(parts, start=1):
    f = here / 'results' / f'{outbase}_s{i}.csv'
    if not f.exists():
        print(f'[a2f] MISSING shard {i} (part {sp}) -- not merging a partial '
              f'table'); sys.exit(1)
    for r in csv.DictReader(f.open()):
        r['part'] = sp
        rows.append(r)
out = here / 'results' / (f'{outbase}_full_' + '_'.join(tags) + '.csv')
fields = ['part'] + [c for c in rows[0] if c != 'part']
with out.open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    w.writerows([{c: r[c] for c in fields} for r in rows])
print(f'[a2f] {ds}: {len(parts)} parts -> {len(rows)} rows in {out}')
for t in tags:
    lab = f'shared_{t}|EEGDnet'
    ns = sorted({int(r['n']) for r in rows if r['denoiser'] == lab})
    ps = sorted({int(r['part']) for r in rows if r['denoiser'] == lab})
    print(f'[a2f] {lab}: n per cell {ns} (expect [{nexp}]), '
          f'{len(ps)}/{len(parts)} parts')
    if ns != [nexp] or len(ps) != len(parts):
        print(f'[a2f] WARNING {lab}: cells are not balanced-per-part')
PY
echo "[a2f] DONE at $(date -Is)"
