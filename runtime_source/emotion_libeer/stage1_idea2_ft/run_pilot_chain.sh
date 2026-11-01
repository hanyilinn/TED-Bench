#!/bin/bash
# Chain the rest of the Stage-1 pilot automatically:
#   1. wait for the 24 fine-tuned checkpoints (6 parts x 4 cells) to exist
#   2. materialise 0dB FT features for parts 10/19/27/36/45 (two GPU lanes)
#   3. run the 6-part 0dB S1b downstream (DGCNN then GCBNet)
#   4. touch a DONE marker
# Logs: /tmp/pilot_chain.log
set -u
B=/data2/ylhan2026/09_Benchmark_EEGDenoise
FTDIR=$B/denoisers/checkpoints_finetuned
PARTS='10 19 27 36 45'
PAIRS='EOG_EEGDnet EMG_EEGDnet EOG_CT_DCENet EMG_CT_DCENet'
echo "[chain] $(date +%T) start; waiting for FT checkpoints (parts 1,10,19,27,36,45)"
# --- 1. wait for checkpoints ---
n=0
while [ $n -lt 360 ]; do
    have=$(for p in $PARTS; do for q in $PAIRS; do
        [ -f "$FTDIR/emotion_seed_p$p/${q}_finetuned.pkl" ] && echo x
    done; done | wc -l)
    [ "$have" -eq 20 ] && { echo "[chain] $(date +%T) all 20 (10..45) FT checkpoints present"; break; }
    sleep 60; n=$((n+1))
done
if [ "$have" -ne 20 ]; then
    echo "[chain] $(date +%T) TIMEOUT waiting for FT checkpoints (have $have/20); aborting"
    exit 1
fi
# sanity: part1 present too
p1=$(for q in $PAIRS; do [ -f "$FTDIR/emotion_seed_p1/${q}_finetuned.pkl" ] && echo x; done | wc -l)
echo "[chain] part1 checkpoints present: $p1/4"
# --- 2. materialise 0dB FT features (two GPU lanes, disjoint parts) ---
echo "[chain] $(date +%T) prep 0dB FT features parts $PARTS on GPU1+GPU3"
cd "$B"
CUDA_VISIBLE_DEVICES=1 nohup python3 -u emotion_libeer/stage1_idea2_ft/prep_ft_features.py \
    --parts 10 19 --snr 0.0 --device cuda:0 > /tmp/ftfeat_g1.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=3 nohup python3 -u emotion_libeer/stage1_idea2_ft/prep_ft_features.py \
    --parts 27 36 45 --snr 0.0 --device cuda:0 > /tmp/ftfeat_g3.log 2>&1 &
P3=$!
wait $P1 $P3
echo "[chain] $(date +%T) prep done (lanes rc=$? )"
# --- 3. S1b downstream 6 parts at 0dB ---
echo "[chain] $(date +%T) S1b downstream DGCNN 6 parts"
CUDA_VISIBLE_DEVICES=1 python3 -u emotion_libeer/stage1_idea2_ft/eval_downstream_pilot.py \
    --model DGCNN --parts 1 10 19 27 36 45 --snr 0.0 \
    > /tmp/s1b_6p_DGCNN.log 2>&1 || echo "[chain] DGCNN step returned rc=$?"
echo "[chain] $(date +%T) S1b downstream GCBNet 6 parts"
CUDA_VISIBLE_DEVICES=1 python3 -u emotion_libeer/stage1_idea2_ft/eval_downstream_pilot.py \
    --model GCBNet --parts 1 10 19 27 36 45 --snr 0.0 \
    > /tmp/s1b_6p_GCBNet.log 2>&1 || echo "[chain] GCBNet step returned rc=$?"
# --- 4. marker ---
touch "$B/emotion_libeer/stage1_idea2_ft/results/PILOT_6P_0DB_DONE"
echo "[chain] $(date +%T) ALL DONE -> results/PILOT_6P_0DB_DONE"
