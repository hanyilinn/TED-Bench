#!/bin/bash
# Bounded EOG-45 extension chain (user-approved scope):
#   1. wait for the FT-feature prep lanes to finish
#   2. backfill the missing base den_{EEGDnet,CT_DCENet}_EOG_+0dB features the
#      canonical corpus split needs (the dep grid only denoised its own split)
#   3. eval_downstream EOG-45 0dB, DGCNN then GCBNet, --out-tag _EOG45
#   4. analyze_eog45.py  ->  results/eog45_holm.csv  (paired Wilcoxon + Holm-of-4)
#   5. touch a DONE marker
# Detached (setsid) with project-local logs so a session teardown cannot kill it.
set -u
B=/data2/ylhan2026/09_Benchmark_EEGDenoise
cd "$B"
L=logs/stage1_prep
mkdir -p "$L"
echo "[eog45] $(date +%T) start; waiting for prep lanes"

# --- 1. wait for prep ---
while pgrep -f 'prep_ft_features[.]py' >/dev/null 2>&1; do sleep 60; done
echo "[eog45] $(date +%T) prep lanes done"

# --- 2. backfill base den_ features (two lanes, disjoint parts) ---
CUDA_VISIBLE_DEVICES=1 python3 -u emotion_libeer/stage1_idea2_ft/backfill_base_den.py \
    --parts $(seq 1 23) --noise-types EOG --snr 0.0 --device cuda:0 > "$L/backfill_g1.log" 2>&1 &
BF1=$!
CUDA_VISIBLE_DEVICES=3 python3 -u emotion_libeer/stage1_idea2_ft/backfill_base_den.py \
    --parts $(seq 24 45) --noise-types EOG --snr 0.0 --device cuda:0 > "$L/backfill_g3.log" 2>&1 &
BF3=$!
wait $BF1; r1=$?
wait $BF3; r3=$?
echo "[eog45] $(date +%T) backfill done (rc=$r1/$r3)"

# --- 3. downstream EOG-45 0dB ---
for M in DGCNN GCBNet; do
    echo "[eog45] $(date +%T) S1b downstream $M (45 parts, EOG, 0dB)"
    CUDA_VISIBLE_DEVICES=1 python3 -u emotion_libeer/stage1_idea2_ft/eval_downstream_pilot.py \
        --model "$M" --parts $(seq 1 45) --noise-types EOG --snr 0.0 \
        --out-tag _EOG45 > "$L/s1b_EOG45_$M.log" 2>&1 \
        || echo "[eog45] $M returned rc=$?"
done

# --- 4. aggregate + Holm ---
echo "[eog45] $(date +%T) analyze_eog45"
python3 -u emotion_libeer/stage1_idea2_ft/analyze_eog45.py > "$L/analyze_eog45.log" 2>&1 \
    || echo "[eog45] analyze returned rc=$?"

# --- 5. marker ---
touch "$B/emotion_libeer/stage1_idea2_ft/results/EOG45_0DB_DONE"
echo "[eog45] $(date +%T) ALL DONE -> results/EOG45_0DB_DONE"
