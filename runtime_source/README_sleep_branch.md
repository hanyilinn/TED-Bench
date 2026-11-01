# Sleep-staging artifact-eval branch (Sleep-EDF-78 + MASS-SS3)

Task-oriented denoising benchmark for **sleep staging** (5 classes W/N1/N2/N3/REM),
the sleep analogue of the MI v2 / emotion / SSVEP branches. Clean *frozen_clean*
denoisers are evaluated by whether they recover staging performance of noisy test
EEG; signal metrics are reported alongside in the 256 Hz denoiser domain.

**Headline (2026-09-14, all three protocols complete).** The sign of the
denoising effect is set by the *decoder*, not by the denoiser. With a frozen or
noise-augmented decoder, denoising costs macro-F1 in every regime and every
artifact but strong-ECG; with a denoiser-aware decoder the same five denoisers
recover +12.3/+16.4 pp on MASS and +6.1/+5.8 pp on Sleep-EDF-78 (family mean,
`all_noisy`, Holm<0.05, positive in 31/31 and 10/10 splits). See
[Phase 2](#phase-2--noise_augmented--denoiser_aware) for the attribution caveat
that comes with the DA number.

Decoders: **DeepSleepNet** (two-stage: per-epoch CNN feature net + recording-
bounded residual BiLSTM over windows of 20 consecutive epochs) and **AttnSleep**
(per-epoch CNN-Transformer). Datasets: **Sleep-EDF-78** and **MASS-SS3**, single
channel (EDF `EEG Fpz-Cz`, MASS `EEG C3-LER`), 100 Hz / 30 s epochs (3000 pts).

## Stage 0 — data (read-only)

Sources under `/data2/zjp0212/{sleepEDF_78,mass_ss3_...}` are **read-only** (owner
zjp0212). This branch only builds an *index* cache, never copies arrays:

    prepared_cache_sleep_v1/{sleepedf78,mass_ss3}/files/{recording}/manifest.json

`prepare_sleep_cache_v1.py` writes per-recording identity manifests (person /
night / channel / unit / class counts / source sha256 / joint contract sha256)
and `plan_audit.json` with all fold constructions. No `.npz` is copied.
Single source of truth for recordings/folds: `tasks/sleep/loader_npz.py`.

## Split protocols (deterministic, person-level)

| paradigm | dataset | splits | construction |
|---|---|---|---|
| subject_wise | sleepedf78 | 10 (`fold_01..10`) | 78 persons → 10 contiguous blocks [8×8 + 7×2]; fold *f*: test block *f*, val block *(f+1)%10*, train the rest |
| subject_wise | mass_ss3 | 31 (`fold_01..31`) | 62 persons → 31 blocks of 2; fold *f*: test block *f*, val *(f+1)%31*, train 58 |
| cross_night | sleepedf78 | 150 (`{person}_N1\|N2`) | same person night1↔night2 (75 two-night persons × 2 directions); train = whole one night (early-stop val = its trailing 20%), test = other night |

cross_night **DeepSleepNet warm-starts** from the leave-person-out subject_wise
fold checkpoint (the fold in whose *test* block the person sits), then fine-tunes
on the train night; AttnSleep fits from scratch. Run subject_wise for a dataset
before its cross_night splits. The 3 single-night EDF persons have no cross-night
split (recorded as skipped).

## Normalization

Per-epoch z-score of the µV signal (decoder input): EDF is stored in **V** and
scaled ×1e6 to µV in the loader, MASS already µV. Class imbalance is handled by
weighted cross-entropy + macro-F1 early stopping (accuracy is never the early-stop
target). Per-epoch decode is the default; DeepSleepNet's paper-style sequence
scoring differs by using its learned window context over consecutive epochs and is
reported as-is.

## Noise path (256 Hz round trip)

Denoisers live at 256 Hz; decoders at 100 Hz. Clean test epochs are resampled
`100 -> 256` (`resample_poly` 64/25, 3000 -> 7680 pts exactly), a per-noise
artifact (`NoiseInjectorV2`, `sfreq=256`, single channel, test partition) is added
at a 0 dB reference, and each SNR is `noise * 10^(-0.05*snr)`. Denoisers run as
512-pt overlap-add (`denoise_overlap_add`). **Every** decode input (clean /
noisy / denoised) is resampled back `256 -> 100`, so all inputs share one nominal
grid and the "clean" reference is the round-tripped clean (not raw 100 Hz).
Signal metrics are computed in the 256 Hz domain against the resampled clean.

Condition key: `{noise_type}_{snr:.1f}dB`, noise types EOG/EMG/ECG/motion, SNRs
−5/0/+5 dB, denoisers EEGIFNet / EEGDnet / SimpleCNN / ResCNN / CT_DCENet.

## Runner

    python run_sleep_artifact_eval.py --dataset {sleepedf78,mass_ss3} \
      --paradigm {subject_wise,cross_night} --split {fold_NN|person_N1|N2} \
      --gpu 1 [--denoisers ... --noise-types ... --snr-levels ...] \
      [--epochs-override N] [--max-fit-epochs N --max-test-epochs N] \
      [--verbose] [--from-scratch]

Writes one resumable manifest per shard:

    results_sleep_artifact_eval_v1/{dataset}/{paradigm}/{split}/manifest.json
        status: training -> evaluating -> complete
        training[frozen_clean/none/{clf}]   checkpoint + kwargs + best epoch
        clean[{clf}][frozen_clean]          decode of round-tripped clean test
        conditions[{cond}][noisy|denoisers] per-(clf,denoiser) task metrics +
                                            256 Hz signal_metrics + y_true.npy

Reruns with the same `run_config` resume from `evaluating` and skip finished
conditions; a `complete` manifest is skipped; a different `run_config` retrains
from scratch. A stored condition is only skipped when it already covers every
requested denoiser + classifier; a partial condition (e.g. a calibration run made
with a denoiser subset) is recomputed, so conditions can be "topped up" later.

`--phase-a` stops right after the clean block (leaves status `evaluating` +
`phase_a` marker): the staged EDF clean-baseline pass runs folds this way, then a
later full pass over the same manifests resumes and appends the condition grid.
`complete` manifests are terminal; to add conditions afterwards, flip status back
to `evaluating` first. GPU 0 is **reserved for the user's emotion runs** — use
GPUs 1/2/3. Classifier checkpoints are dumped on CPU (and loaded with a CPU-map
`default_restore_location` shim) so they resume under any `CUDA_VISIBLE_DEVICES`
mapping — never train with >1 device visible and expect the pickle to port. Phase
B decode is RAM-hungry (~12 GB RSS/runner): run ≤3 concurrent on this host (1
per GPU) — 6 concurrent OOM-killed the host once (cgroup `oom_kill`).

## Queue / status

    scripts/run_sleep_artifact_eval_queue.sh      # one job per (dataset,paradigm,split)
    scripts/sleep_artifact_status.sh              # completeness per combo + queue state

Stage rollout via `STAGE="edf_sw mass_sw cross_night"` (default all); default
`GPU_LIST="1 2 3"`, 2 slots/GPU. See header comments for env overrides.

**GPU policy** (as set in `scripts/launch_sleep_chain_detached.sh`). One runner
per GPU, enforced by the queue's own `flock -n -E 75 gpu_<n>_slot_1.lock` — so
the nvidia-smi gate only has to keep us off a card someone else is filling.
`MIN_FREE_MIB=8000` (raised from 6000 on 2026-09-14) covers our measured ~4.6 GB
Phase-2 footprint with ~3.4 GB of headroom. The gate is an *admission* test and
says nothing about the card afterwards: on 2026-09-13 00:13 GPU2 passed a 6000
gate, then `liqinfeng` (6670 MiB) and `zjp0212` (2780 MiB) landed on it six
minutes later and our runner died in its first training step
(`torch.cuda.OutOfMemoryError`, `exit_code=1`). `MAX_UTIL_PCT` is deliberately
100, i.e. **off**: a util ceiling cannot tell our runner from another user's job,
and because ours pins its card at 95-99 %, any ceiling below that permanently
disqualifies every card we are already using — the gate then has nothing to hand
out even though the flock would have serialised correctly.

**`WORKERS` must equal the number of cards the gate can actually hand out**, and
that number moves with the machine. `run_task` parks until its budget runs out
and then writes `status=failed stage=gpu_wait`, handing the task back to xargs —
**which never re-dispatches it**. With more workers than usable cards the surplus
ones can only spend that budget and lose their fold: on 2026-09-11 the chain ran
`WORKERS=4` under the old `MIN_FREE_MIB=8000 & MAX_UTIL_PCT=50` gate, which was
already unsatisfiable while our own three runners held the cards, putting the 4th
worker on course to fail one fold per hour. Concurrency is capped by the flock,
not by util. On 2026-09-13 the reverse happened — `liqinfeng` + `zjp0212` took
GPU 0/1/3, leaving GPU2 as the only card past the gate, which serialised three
workers onto one card. `mass_sw fold_13` parked from 12:43 and at 18:49 exhausted
the then-default `PARK_HOURS=6` (360 min) budget, was handed back and lost; it was
re-queued by hand the next morning. The budget default is now `PARK_HOURS=24`:
a fold that waits a day is still recoverable, a fold handed back is gone.

**Re-queueing a lost fold** (used three times: `fold_02`, `mass_sw fold_01`,
`fold_13`). Start a one-worker queue in a *separate* `QUEUE_DIR` and symlink its
`gpu_<n>_slot_1.lock` files to the chain directory's, so the task lists stay
independent while the flock still enforces one runner per GPU across both queues
(`flock` follows the symlink and locks the same inode). Use a stricter gate
(`MIN_FREE_MIB=8000`) and `PARK_HOURS=24`, since admission is only tested once.
Taking the *last* remaining fold rather than the next one avoids racing xargs for
a line it is about to dispatch — and if it does collide, the runner's own
`.phase2.lock` refuses the second process rather than running the shard twice
(observed on `fold_30`: `RuntimeError: Result shard already running`).

**Restarting without spending the park budget.**
`scripts/relaunch_chain_after_drain.sh` waits for every runner to exit before
starting the chain, so a fresh chain's workers each take a slot on their first
ask. It holds the watchdog's own `queue_sleep_chain/watchdog.lock` (leaving fd 9
open across `exec`) so the cron watchdog cannot start a second chain inside the
same window; the lock is released when the chain exits, which is exactly when
the watchdog should be able to act again. Do **not** edit a queue or chain script
while it is executing: bash re-reads a script by byte offset, so a change to the
header makes the running copy continue at the wrong position.

## Analysis

    python analysis_sleep_artifact_eval/analyze_sleep_artifact_eval.py

Reads complete manifests and writes (into `analysis_sleep_artifact_eval/`):
task_metrics_long.csv, clean_baseline_check.csv, aggregated.csv (mean±std over
splits per cell), denoising_quality.csv (256 Hz signal metrics),
tug_cgr_long.csv + `ANALYSIS_SLEEP_ARTIFACT_EVAL.md`. Headline task metric is
**macro_f1**; per-class F1 columns `f1_class_0..4` map to W/N1/N2/N3/REM.
TUG/CGR are macro-F1 gains of denoised over noisy, re-anchored to the split's own
clean headroom (the earlier MI/emotion/SSVEP reports use the same structure).
Both the cell reader and the TUG/CGR block are **protocol-generic**: they
discover protocols from the manifest instead of naming `frozen_clean`, so
Phase-2 adds `noise_augmented` / `denoiser_aware` rows to every table on the
next run with no analyzer edit. `denoiser_aware` has no raw-noisy leaf of its
own (the DA classifier is never fed raw noise), so DA utilities are scored
against the frozen raw-noisy baseline — the SSVEP convention. Re-running the
analyzer on Phase-1-only data is bit-identical (4920 TUG rows).

## Staged clean-baseline rollout

Each stage ships a clean table for confirmation before the next is launched.
Fold_01 is the calibration shard.

| stage | scope | splits | status |
|---|---|---|---|
| 0 | loader + cache + plan audit | — | done |
| 1 | vendor + adapters + dev_sleep_parity | — | done |
| 2 | sleepedf78 subject_wise Phase A (clean baselines; fold_01 also calibrated Phase B timing) | 10 | done — table above |
| 2b | sleepedf78 subject_wise Phase B (condition grid) | 10 | done — Phase-B tables below |
| 3 | mass_ss3 subject_wise Phase A (clean baselines) | 31 | done — table above |
| 3b | mass_ss3 subject_wise Phase B (condition grid) | 31 | done — MASS replication below |
| 4 | sleepedf78 cross_night Phase A (within-subject, warm-start) | 150 | done — table above |

Clean-baseline numbers land in this table as stages complete (mean±sd over
splits; protocol's own deterministic folds, per-epoch decode, 256 Hz round-trip):

| combo | classifier | accuracy | balanced_acc | macro_f1 | kappa |
|---|---|---|---|---|---|
| sleepedf78 subject_wise (10 folds) | DeepSleepNet | 0.805±0.030 | 0.777±0.036 | 0.738±0.051 | 0.731±0.045 |
| sleepedf78 subject_wise (10 folds) | AttnSleep | 0.709±0.056 | 0.689±0.053 | 0.629±0.071 | 0.608±0.073 |
| mass_ss3 subject_wise (31 folds) | DeepSleepNet | 0.841±0.035 | 0.810±0.038 | 0.785±0.043 | 0.770±0.048 |
| mass_ss3 subject_wise (31 folds) | AttnSleep | 0.752±0.060 | 0.729±0.042 | 0.684±0.058 | 0.652±0.075 |
| sleepedf78 cross_night (150 splits) | DeepSleepNet | 0.807±0.079 | 0.749±0.101 | 0.710±0.112 | 0.724±0.110 |
| sleepedf78 cross_night (150 splits) | AttnSleep | 0.666±0.110 | 0.574±0.103 | 0.532±0.115 | 0.528±0.139 |

DeepSleepNet > AttnSleep holds on every fold (literature ordering). Per-class
macro-F1 (DSN, 10 folds): W 0.92, N1 0.50, N2 0.81, N3 0.65, REM 0.81 — N1 is the
hard stage for both decoders; N3 has high fold variance (people differ strongly
in slow-wave amount).

## Phase B — sleepedf78 subject_wise condition grid (10 folds, frozen_clean)

Full grid = 4 artifacts (EOG/EMG/ECG/motion) × 3 SNR (−5/0/+5 dB) × 5 denoisers.
Noisy row = artifact-injected round-tripped EEG, no denoising. Denoised rows =
frozen_clean denoiser output. Report `analysis_sleep_artifact_eval/`.

**Denoising only pays at strong artifact for recoverable types; otherwise it
hurts staging.** Win-rate = fraction of the 10 folds where a denoiser lifts
denoised macro-F1 above the *noisy* macro-F1 (DeepSleepNet):

| noise | −5 dB | 0 dB | +5 dB |
|---|---|---|---|
| ECG | 1.0 (all 5) | 0.7–1.0 (all but CT_DCENet) | 0.0–0.2 |
| EMG | 0.1–0.6 (SimpleCNN best) | 0.0 (all hurt) | 0.0 |
| EOG | 0.0 (all hurt) | 0.0 | 0.0 |
| motion | 0.0–0.3 (ResCNN best) | 0.0 | 0.0 |

Only ECG at −5/0 dB is consistently recovered (e.g. DSN macro-F1
0.158 → EEGIFNet 0.422 at −5 dB). At mild artifact the classifier already copes
and every denoiser makes staging worse (e.g. EOG 0 dB DSN noisy 0.680 →
best denoiser 0.287; EMG +5 dB noisy ≈ clean 0.733 → denoised 0.19–0.42).

**256 Hz signal metrics do not predict the task effect.** SNR_improvement is
positive only at −5 dB (+2.7…+3.9 dB), ≈0 at 0 dB, and *negative* at +5 dB
(−5.4…−7.3 dB). The per-class mechanism is stark: at EOG 0 dB the five denoisers
collapse slow-wave staging — N3 F1 → 0.00 and N2 F1 → 0.03–0.33 for every
denoiser (clean N3 0.65 / N2 0.81; noisy 0.57 / 0.77) — the denoised epochs have
lost the oscillatory structure (slow waves, spindles) the staging net keys on,
and predictions collapse toward W. This is the empirical confirmation of the
"denoisers may treat slow-wave/delta as drift" risk above.

**Takeaway**: test-time frozen denoising does not transfer to sleep staging as a
general tool; it is useful only for strong ECG (and marginal EMG/motion at −5 dB).
Phase-2 (denoiser-aware / noise-augmented training) is the natural follow-up the
grid motivates.

## Phase B — mass_ss3 subject_wise (31 folds) replicates it

Same grid; clean DSN macro-F1 0.785. The pattern repeats on the second dataset
(C3-LER channel, 62 persons), so the negative result is **not** Sleep-EDF-specific.

**Win-rate (DSN)** — as on EDF, denoising wins at −5 dB for the recoverable
artifacts and essentially nowhere else:

| noise | −5 dB | 0 dB | +5 dB |
|---|---|---|---|
| ECG | 1.0 (all 5) | 0.87–1.0 (all 5) | 0.19–0.74 (EEGIFNet/EEGDnet) |
| EMG | 0.0–0.81 (SimpleCNN best) | 0.0–0.03 | 0.0 |
| EOG | 0.0–0.42 (EEGDnet only) | 0.0 | 0.0 |
| motion | 0.03–0.81 (ResCNN best) | 0.0–0.03 | 0.0 |

**−5 dB recovery (DSN macro-F1, noisy → best denoiser)** — the *same* denoisers
win per artifact on both datasets:

| noise | sleepedf78 | mass_ss3 |
|---|---|---|
| ECG | 0.158 → EEGIFNet 0.422 | 0.048 → EEGDnet 0.565 |
| EMG | 0.323 → SimpleCNN 0.415 | 0.353 → SimpleCNN 0.463 |
| EOG | 0.478 → EEGDnet 0.316 (still < noisy) | 0.419 → EEGDnet 0.370 (still ≈ noisy) |
| motion | 0.423 → ResCNN 0.366 (< noisy) | 0.312 → ResCNN 0.426 (> noisy) |

**Mechanism is identical**: at EOG 0 dB the denoisers drive N3 F1 to **0.00** on
MASS as well (clean N3 0.748 → denoised 0.00; EEGIFNet additionally flattens
W→0.19, N2→0.03), i.e. the slow-wave/spindle structure is destroyed and
predictions collapse. **SNR_improvement** repeats the EDF shape (−5: +2.4…+3.5;
0: −0.9…−2.6; +5: −5.7…−7.6), again decoupled from the task effect.

Net: the sleep-branch headline — *frozen test-time denoising does not transfer to
sleep staging; only strong ECG (and EMG/motion at −5 dB) is rescued, and mild
artifact is actively harmed* — replicates across both datasets and both decoders.

## Replay tree — per-epoch predictions and the preservation control

`run_sleep_artifact_eval.py` stores aggregate metrics only, so two questions the
branch needs cannot be answered from `results_sleep_artifact_eval_v1` alone:

1. **Was a per-epoch decision rule the missing piece?** Requires per-epoch
   predictions, not macro-F1.
2. **Is the damage caused by the injected artifact, or by the denoiser?** The
   grid only ever denoises a *noisy* signal, so artifact and denoiser move
   together.

`scripts/sleep_replay_predictions.py` therefore rebuilds each shard's signals
from the clean test epochs and replays the decoders over them, into
`results_sleep_replay_v1/{dataset}/{paradigm}/{split}/`, storing per-epoch int8
argmax under `preds/`. Rebuilding is **gated**: the reconstructed noisy and
denoised arrays must hash to the `noisy_sha256` / `denoised_sha256` the original
run recorded, and the replayed clean metrics must equal the stored clean block
(verified: 0.0 absolute difference). A shard whose rebuild fails the gate is
refused rather than silently analysed.

This adds two arms the artifact grid does not have:

| arm | cell key | what it isolates |
|---|---|---|
| `clean_denoised` | `clean_denoised/{noise}/{den}/{clf}` | `denoise(clean)` — **no artifact injected anywhere** |
| `noisy` | `conditions/{cond}/noisy/{clf}` | the artifact alone, no denoising |

`clean_denoised` is the preservation control. Every other branch of this
benchmark (MI included) denoises only noisy input, so it can never separate
"the artifact was removed" from "the signal was distorted". This arm does: any
metric it loses is damage to the staging signal itself.

**Result (191/191 shards, 7640 preservation cells).** Δ macro-F1 of
`denoise(clean)` vs clean, identical per-noise ordering in all three regimes —
**EOG worst > EMG > motion > ECG least bad** — with CT_DCENet (−0.409) worst to
EEGDnet (−0.313) best across denoisers, reproducing the signal-domain ranking.
Aggregate Δ: EDF subject_wise −0.355 (100% of cells negative), MASS subject_wise
−0.396 (98.8%), EDF cross_night −0.335 (98.2%). `CC` 0.61–0.86 and `RRMSE`
0.59–0.81: the denoisers alter clean EEG substantially.

## P0b — oracle / selective-denoising bound

Phase B says "the denoised arm is usually worse than the noisy arm". That is
compatible with two very different worlds:

- **(i)** the denoisers often contain the right answer and the benchmark simply
  lacks a good per-epoch selector;
- **(ii)** the denoisers destroy information, so where the noisy path is wrong no
  denoiser is right either, and *no* selector can help.

`analysis_sleep_replay/analyze_sleep_oracle.py` separates them using the replayed
per-epoch predictions. For every (split, classifier, condition), with ground
truth: `rescued` = epochs where noisy is wrong and ≥1 denoiser is right (all a
selector can win), `destroyed` = the reverse (all it can lose). Two full-
recording ceilings are then built:

- **`oracle_all`** — per-epoch, take any correct source among {noisy} ∪ {5
  denoisers}, else the noisy prediction. The ceiling of *every* per-epoch
  selection rule.
- **`oracle_den_forced`** — denoising is mandatory: a correct denoiser where one
  exists, else the per-epoch majority vote across the five. The ceiling of a
  pure-denoising pipeline.

**Result (984 cells = 41 splits × 12 conditions × 2 classifiers).**

| dataset / paradigm | clf | noisy | best single | oracle_all | oracle_den_forced |
|---|---|---:|---:|---:|---:|
| mass_ss3 / subject_wise | AttnSleep | 0.467 | 0.421 | **0.716** | 0.479 |
| mass_ss3 / subject_wise | DeepSleepNet | 0.516 | 0.476 | **0.764** | 0.540 |
| sleepedf78 / subject_wise | AttnSleep | 0.470 | 0.365 | **0.706** | 0.473 |
| sleepedf78 / subject_wise | DeepSleepNet | 0.537 | 0.392 | **0.733** | 0.484 |

Two readings, and they point the same way:

- A selector free to **fall back on the noisy signal** has large headroom
  (`oracle_all` +0.20…+0.25 macro-F1 over noisy). The information is there.
- A pipeline that **must denoise** gains essentially nothing, and on
  `sleepedf78/DeepSleepNet` is *worse* than doing nothing (0.484 vs 0.537).
  That is a **clairvoyant** pipeline, so no better decision rule closes the gap.

The negative result is therefore about destroyed information, not a missing
selector. Pooled `rescued`/`destroyed` is ≈1.29 in three of four regimes (0.99
for EDF+DeepSleepNet) — over all conditions a perfect selector wins roughly what
it loses, so the outcome is decided by *which stage*, not by how clever the rule
is.

## P0b — where the destruction lands: N3

Per-true-stage recall from the same analysis. `oracle_den rec` is the forced-
denoising ceiling — the column that separates "the wrong selector is being used"
from "no selector can help":

| dataset / paradigm | clf | stage | support | noisy rec | oracle_all rec | oracle_den rec |
|---|---|---:|---:|---:|---:|---:|
| sleepedf78 / subject_wise | AttnSleep | W | 6595 | 0.673 | 0.864 | 0.704 |
| sleepedf78 / subject_wise | AttnSleep | N1 | 2152 | 0.469 | 0.861 | 0.806 |
| sleepedf78 / subject_wise | AttnSleep | N2 | 6913 | 0.396 | 0.646 | 0.475 |
| sleepedf78 / subject_wise | AttnSleep | **N3** | 1304 | 0.641 | 0.670 | **0.041** |
| sleepedf78 / subject_wise | AttnSleep | REM | 2584 | 0.535 | 0.780 | 0.674 |
| sleepedf78 / subject_wise | DeepSleepNet | **N3** | 1304 | 0.567 | 0.602 | **0.043** |
| mass_ss3 / subject_wise | AttnSleep | **N3** | 247 | 0.560 | 0.689 | **0.140** |
| mass_ss3 / subject_wise | DeepSleepNet | **N3** | 247 | 0.666 | 0.878 | **0.366** |

N1 gains the most from a selector (+0.39); **N3 cannot be recovered by any
rule** — even the clairvoyant forced-denoising ceiling reaches 0.04 on EDF, and
its `oracle_all` sits barely above noisy because on N3 the denoisers are right on
almost no epoch where the noisy path is wrong (`rescued` 40–45 vs `destroyed`
704–828).

### Why: the denoisers strip the delta band

`analysis_sleep_replay/analyze_sleep_n3_probe.py` uses the `clean_denoised` arm
— no artifact anywhere — to compare per-stage recall of `clean` against
`denoise(clean)`. All five denoisers, in every regime, collapse N3:

| regime | clf | clean N3 rec | denoise(clean) N3 rec |
|---|---|---:|---:|
| sleepedf78 / subject_wise | AttnSleep | 0.903 | **0.086** |
| sleepedf78 / subject_wise | DeepSleepNet | 0.832 | **0.095** |
| sleepedf78 / cross_night | AttnSleep | 0.626 | **0.092** |
| sleepedf78 / cross_night | DeepSleepNet | 0.691 | **0.076** |
| mass_ss3 / subject_wise | AttnSleep | 0.858 | **0.185** |
| mass_ss3 / subject_wise | DeepSleepNet | 0.837 | **0.254** |

W and N1 are barely touched (Δ −0.34…+0.05 and −0.34…+0.07); N2 and REM lose
−0.20…−0.53. Consistent with the denoiser ranking: CT_DCENet damages most
(−0.368 pooled recall), ResCNN least (−0.291), the same order the preservation
arm sees in macro-F1.

The stored `signal_metrics` cannot explain this — `compute_psd_distance` is an
*unsigned* log-spectral distance, so it ranks denoisers but never says which way
the spectrum moved. `scripts/dev_sleep_band_probe.py` measures the direction on a
balanced 3000-epoch sample (600 per stage) of EDF `fold_01`, pooling the 5
denoisers × 4 artifact conditionings:

| stage | clean delta share | Δ delta | Δ theta | Δ alpha | Δ low_gamma |
|---|---:|---:|---:|---:|---:|
| W | 0.75 | −11.01 | −5.21 | −1.28 | −5.41 |
| N1 | 0.67 | −9.91 | −5.36 | −1.48 | −4.84 |
| N2 | 0.76 | −10.62 | −5.70 | −1.40 | −2.31 |
| **N3** | **0.92** | **−13.31** | −5.71 | −1.06 | −0.07 |
| REM | 0.68 | −9.98 | −5.81 | −1.55 | −4.41 |

(Δ in dB, `10·log10(denoise(clean)/clean)`; delta share is the fraction of
0.5–50 Hz power, from sums.)

The denoisers act as **low-frequency suppressors** — delta −10…−13 dB, theta
−5…−6 dB, alpha −1…−1.5 dB. N3 is **92% delta power by construction**, so it
takes the heaviest suppression (−13.3 dB, ≈21× in power) on the very band that
defines it. That is the mechanism, and it is a property of the denoisers applied
to clean EEG, not of the injected artifact.

**Caveat.** This explains why the slow-wave stages collapse; it does not by
itself explain why W recall *improves* slightly under `denoise(clean)` (W also
loses 11 dB of delta). The claim here is limited to what was measured: the
suppression is strongest at low frequencies, N3 depends on them most, and N3 is
what collapses.

## Phase 2 — noise_augmented / denoiser_aware

`run_sleep_phase2_eval.py` ports MI's two Phase-2 protocols. It **appends** to
the same `manifest.json` the Phase-1 grid wrote and never rewrites the frozen
cells; a shard is only eligible once its frozen grid is `complete`.

Semantics are MI's verbatim: a balanced-then-shuffled artifact assignment, SNR
drawn uniformly from the configured levels, and a 50/50 clean/variant mix, with
one model per (denoiser, classifier) for `denoiser_aware`. The single structural
change is the round trip — MI's decoders read 256 Hz so it augments in the
decoder domain, while sleep's decoders read 100 Hz and the denoisers accept only
256 Hz:

```
clean_100 -> _to256 -> +noise -> _to100                      = noisy_100
clean_100 -> _to256 -> +noise -> denoise -> _to100           = denoised_100
```

The injection and denoising passes both derive their per-epoch artifact
assignment from the same seeded shuffle, so `denoiser_aware` trains on the
denoised form of the *same* perturbation `noise_augmented` sees (locked by
`tests/test_sleep_phase2.py`).

**Self-checks.** Before any Phase-2 training, the runner rebuilds the test-domain
signals and requires (a) the rebuilt noisy/denoised arrays to hash to Phase 1's
stored `noisy_sha256`/`denoised_sha256`, and (b) the frozen classifier replayed
on the rebuilt denoised array to reproduce Phase 1's `frozen_clean` cell exactly.
Both pass on a real shard, so the new protocols cannot silently measure a
different signal path than the grid they extend.

**Cost and rollout.** 12 training passes per split (1 aug + 5 DA, × 2
classifiers) plus the training-set denoising — EDF subject_wise ≈14.5 GPU·h/fold
(≈158 GPU·h over 10 folds), MASS subject_wise ≈5.1 GPU·h/fold (≈173 GPU·h over
31). DeepSleepNet is ~71% of it. `scripts/run_sleep_phase2_queue.sh` runs it,
3-way on whichever cards the gate can hand out; `scripts/launch_sleep_chain_detached.sh`
chains the three remaining stages and gates the start on the replay queues
draining so the host never runs more than three runners.

**Augmented-mix disk cache.** Building the augmented training mix is pure
recomputation from (clean, noise types, SNR levels, injector, seed) and costs
~500 s per mix — about 17 min per fold for the fit+val pair, paid twice because
`denoiser_aware` rebuilds what `noise_augmented` already built.
`_cached_balanced_noisy_mix` stages each build in the split's own cache dir and
reuses it on the second pass. The key hashes `PHASE2_REVISION`, the split's
`identity_sha256`, the seed, the noise/SNR config and the injector's identity
(class, sfreq, seed, artifact partition, channels), so a hit is only reachable
for an identical build; the stored array's own sha256 is re-verified on load and
anything unreadable, truncated or mismatched is rebuilt rather than served.
Writes go through `.tmp` + `os.replace`, so a kill mid-write cannot leave a
partial cache behind. Locked by `AugmentedMixCache` in
`tests/test_sleep_phase2.py` (bit-identical hit, corrupt and unreadable
fallbacks, no seed/kind/identity collisions).

**Provenance caveat.** The cache landed after EDF folds 01-04 had already
started, so those folds ran the pre-cache runner while folds 05-10 (and the
re-queued fold_02) run the post-cache one — the frozen folds therefore carry
different `code_sha256` values within a single regime. The change is
result-neutral by construction (a bit-identical shortcut, proven by test), but
the smear is recorded here rather than left silent.

### Phase-2 results (2026-09-14)

All three stages are complete: `edf_sw` Phase-2 10/10, `cross_night` frozen grid
150/150, `mass_sw` Phase-2 31/31. Family-mean recovery (denoised − raw noisy, pp
macro-F1, `all_noisy`, Holm over each stratification):

| regime | clf | frozen | noise_augmented | denoiser_aware |
|---|---|---:|---:|---:|
| mass_ss3 / subject_wise (n=31) | AttnSleep | −16.23 | −28.66 | **+12.29** |
| mass_ss3 / subject_wise (n=31) | DeepSleepNet | −22.92 | −36.55 | **+16.39** |
| sleepedf78 / subject_wise (n=10) | AttnSleep | −18.95 | −28.27 | **+6.14** |
| sleepedf78 / subject_wise (n=10) | DeepSleepNet | −24.88 | −37.75 | **+5.78** |
| sleepedf78 / cross_night (n=75) | AttnSleep | −14.09 | — | — |
| sleepedf78 / cross_night (n=75) | DeepSleepNet | −23.35 | — | — |

Every DA cell is Holm-significant and positive in 31/31 and 10/10 splits; every
frozen and aug cell is Holm-significant and negative in 31/31 and 10/10. Protocol
contrasts (family mean, `all_noisy`) are all Holm<0.05: `DA > frozen` +28.5/+39.3
(MASS) and +25.1/+30.7 (EDF), `DA > aug` +41.0/+52.9 and +34.4/+43.5,
`aug > frozen` −12.4/−13.6 and −9.3/−12.9. Note that `aug` *raises* the noisy
baseline a lot — headroom `clean − noisy` falls from 21.67 to 5.42 pp (MASS
AttnSleep) and 26.86 to 9.56 (DeepSleepNet) — while still making the denoised arm
worse, so adaptation alone is not what the DA number is measuring.

**What the DA number is, and is not.** `denoiser_aware` never sees raw noise (its
classifier is only ever fed clean or denoised input), so its recovery is scored
against the *frozen* raw-noisy reference — the SSVEP convention. That makes
+12.3 pp a **whole-pipeline** comparison (adapted decoder + denoising) against a
frozen decoder on raw noise, not an isolated marginal value of the denoiser.
The arm that isolates adaptation is `noise_augmented`, and there the marginal
value of denoising is *more* negative than with a frozen decoder. The consistent
reading is therefore: the five denoisers have positive downstream value only when
the decoder is trained on the denoiser's own output — input-distribution matching,
not denoising quality (the augment/DA pair share the identical seeded
perturbation, per the self-check above). Two further brakes on the claim:
like-for-like (denoised DA vs the clean reference) is still −9.4/−10.5 pp (MASS)
and −9.7/−14.4 pp (EDF), i.e. 4-5× smaller than frozen's −37.9/−49.8 but not
zero; and the positive arm is concentrated in the same conditioning as the frozen
exception — ECG +33.4 pp, EMG +5.1, motion +3.2, EOG −1.2 (family mean over
regimes), and by SNR −5 dB +25.4, 0 dB +10.8, +5 dB +0.7 (ns) on MASS AttnSleep.

`cross_night` remains frozen-only: Phase 2 was queued for the two subject-wise
regimes and the within-subject regime has not been run under DA/aug.

### The DA arm was invisible to the report until 2026-09-14

The first Phase-2 report covered only `frozen_clean` and `noise_augmented`
(`sig_family.csv` had 160 rows, none of them DA). Two independent defects, both
silent:

1. `denoiser_aware` owns one clean model **per denoiser**, so
   `clean.denoiser_aware` is a `{denoiser: metrics}` map. The analyzer's `_cell`
   collapsed it into a single protocol-level cell, which yielded a clean row
   carrying `n_epochs` and no metrics — blank in `clean_baseline_check.csv` and
   easy to misread as "not evaluated yet".
2. `paper_significance_sleep.py` discovered its paired-test units from the CLEAN
   store alone. With (1) in place, `units_of(..., "denoiser_aware")` returned an
   empty list, every DA delta came back empty, and `if len(d)` skipped the row —
   so the protocol vanished with no warning, the same failure mode that
   protocol-hardcoding caused before.

Fixed by `_clean_cells` (emits one clean row per denoiser) and by `units_of`
unioning all three leaf stores, so a missing leaf can no longer delete a
protocol; headroom is now explicitly restricted to protocols that own a
raw-noisy leaf (DA has none, and scoring it against the frozen leaf would just
duplicate the frozen row). `fig5_noise_stratification.py` was likewise
frozen-hardcoded and is now one panel per protocol. Locked by
`tests/test_sleep_analysis_protocols.py` (5 tests: per-denoiser clean rows,
DA units/deltas/contrasts survive, headroom undefined for DA). The regression
test reproduces the old behaviour — it asserts DA *is* covered — rather than
only asserting the new code runs.

## Statistics and reporting

`analysis_sleep_artifact_eval/paper_significance_sleep.py` turns
`task_metrics_long.csv` into paired significance tables
(`paper_stats_sleep/sig_*.csv` + a generated `SIGNIFICANCE_SLEEP.md`), mirroring
the MI and SSVEP layers. Headline metric is **macro-F1**; four comparison kinds
are tested — `headroom` (clean − noisy), `recovery` (denoised − reference),
`net_vs_clean`, and `protocol` (family-mean gain, DA/aug vs frozen) — over the
three SNR tiers, `all_noisy`, and the four noise types.

Two decisions worth stating, because both change the numbers:

- **Unit of the paired test.** `subject_wise` folds are person-disjoint, so each
  fold is one unit (n = 10 EDF, 31 MASS). `cross_night` is not: all 75 persons
  contribute two splits (both night directions), so its 150 splits carry only 75
  independent units. The unit is collapsed to the **person** there (the two
  directional deltas are averaged before testing), and the `unit` column records
  which rule applied. `--unit split` re-runs everything at split level for a
  sensitivity read — it is anti-conservative, which is why it is not the default.
- **Family means are the headline.** Testing each of the 5 denoisers separately
  puts 5 × 8 = 40 highly correlated tests in one Holm block, which on the 10-fold
  EDF regime inflates every p to the block cap (0.078) *even when all 10 folds
  agree in sign*. `recovery_family` / `net_vs_clean_family` average the five
  denoisers within each unit first, then test once per stratification. The
  per-denoiser rows are still written, uncorrected families and all.

**Result — the negative headline is statistically significant, not noise.**

| dataset / paradigm | clf | recovery (family) | net vs clean (family) |
|---|---|---:|---:|
| mass_ss3 / subject_wise | AttnSleep | **−16.23** [−18.17, −14.27] | **−37.90** [−40.77, −34.97] |
| mass_ss3 / subject_wise | DeepSleepNet | **−22.92** [−24.44, −21.42] | **−49.78** [−51.65, −47.85] |
| sleepedf78 / subject_wise | AttnSleep | **−18.95** [−22.55, −15.58] | **−34.77** [−39.53, −30.60] |
| sleepedf78 / subject_wise | DeepSleepNet | **−24.88** [−27.73, −22.15] | **−45.04** [−48.29, −41.81] |

(pp macro-F1, `all_noisy`; every row Holm-corrected p < 0.05.)

**The stratification independently reproduces the oracle analysis.** Splitting
the family mean by condition noise type, the *only* group with positive recovery
is **ECG** (+26.3 / +22.0 pp on MASS, +5.3 / +6.0 on EDF) and the worst is
**EOG** (−41.9 / −53.2 pp); `all_noisy` sits between because averaging 12
conditions dilutes ECG's gain. That is the same asymmetry `analyze_sleep_oracle.py`
found from the per-epoch `rescued`/`destroyed` counts, computed by an entirely
different route — the ECG-only denoising direction is real, and it is swamped by
EOG in the pooled average.

## Semantics & risks

- **Literature parity is order-of-magnitude, not bit-for-bit**: split/scoring
  conventions differ (DeepSleepNet reports ~82 acc / macro-F1 ~77 on Sleep-EDF;
  AttnSleep ~81/~75 — ours are per-epoch decode on our own 10-fold). We anchor to
  this repository's deterministic protocol.
- **DeepSleepNet is a two-stage model**; cross_night fine-tunes stage 2 only
  (warm-start), so within-subject numbers reflect the fold-pretrained + fine-tuned
  pipeline, not a from-scratch single-night fit (the latter starves on ~1 night of
  data — do not expect from-scratch single-night DSN to be competitive).
- **cross_night early-stop val is temporally adjacent to the training tail**
  (audited 2026-09-10). `_load_split` splits the train night at 80%: fit =
  `epochs[:0.8n]`, val = `epochs[0.8n:]` of the *same* night, so the model-selection
  criterion is scored on epochs that immediately follow training. There is **no
  prediction leakage** — fit and val are separate arrays with separate `rec_ids`,
  and `DeepSleepNet`'s windows are recording-bounded (`_segments`), so no window
  straddles the boundary — and the **test night is a different night**, so the
  reported test metrics are unbiased. The bias is confined to model selection
  (early stop is optimistic), it is identical for the clean/noisy/denoised arms,
  and therefore cancels in every paired Δ the branch reports. Subject-wise folds
  are person-disjoint and carry no such caveat, which is why they anchor the
  absolute clean baselines.
- **Slow-wave/N3 content** is not merely suspected to look like baseline drift
  to denoisers — it is measured. On artifact-free input, `denoise(clean)` drops
  N3 recall from 0.83–0.90 to 0.08–0.25 in all five denoisers and all regimes,
  and the signed band probe shows why: the denoisers are low-frequency
  suppressors (delta −10…−13 dB) and N3 is 92% delta power. The consequence for
  interpretation is that on sleep the frozen-denoising negative result is **not**
  a selector problem — the clairvoyant forced-denoising ceiling is ≈ the noisy
  baseline — so a better decision rule is not a promising direction here. Signal
  and task metrics are both reported, but only the signed probe says which way
  the spectrum moved (`compute_psd_distance` is unsigned).
- **Phase 2 (`noise_augmented` / `denoiser_aware`)** is implemented by
  `run_sleep_phase2_eval.py` and appends to the same manifests (`protocols`
  stays `(frozen_clean,)` for the Phase-1 grid, which is never rewritten).
  Rollout is staged — EDF subject_wise first, then MASS subject_wise — because
  it costs ~331 GPU·h and its result is only interpretable next to the frozen
  arm it extends. cross_night Phase 2 is deliberately not queued: it needs its
  frozen grid laid down first.
