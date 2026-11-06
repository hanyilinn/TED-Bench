# −7…+2 dB fixed-weight extension (2026-11-05)

This is a separate, frozen test-SNR extension. It does not replace the original
v1 contract or retroactively change training distributions. Preserve every
checkpoint and every historical result, including +5 dB.

## OOM recovery revision (2026-11-06)

The R4 scheduler drained after a CUDA OOM in
`mi/results_mi_v2_artifact_eval_5den/mi_bci/zero_cal/fold_3`.
All five pilots had passed; 28 jobs were complete (18 MI, 9 sleep, 1 DEAP).
This was a resource failure, not final acceptance. Its logs and partial results
remain, with an additional small evidence snapshot under `scheduler_r5/prior_evidence`.

The independently deployed `scheduler_r5/schedule_snr_progressive.py` uses
`--resume-stopped` only after confirming the previous coordinators and workers
have exited and both queue locks are free. It keeps the exact R3 worker code,
registry, weights, inference batches and outputs. It validates and reuses all
completed jobs and continues partial jobs from their existing atomic manifests.

Recovery admits at most two regular workers per GPU with 5,000 MiB free at
admission plus startup reservations. CUDA OOM alone permits up to three retries,
with a 60-second cooldown, at least 6,000 MiB free, and no other benchmark worker
on the retry GPU. Other users' processes are not killed; their memory use still
counts in actual free memory. OOM retry history is saved, and numerical/parity
or other errors still stop new dispatch. This changes scheduling only.

Current status is `run_r3/recovery_status.json`; errors are in
`run_r3/recovery_failed.json`; retries in `run_r3/recovery_attempts.json`;
log in `scheduler_r5/scheduler.log`. Prior R3/R4 failure files are historical
evidence and must not be confused with the R5 status. The Codex automation
remains paused. Final acceptance still requires 556 jobs and 72 strata.

## Progressive scheduling revision (2026-11-05, 23:30 Asia/Shanghai)

Following the user's request to fill idle GPUs with two to three workers each,
the scheduler now releases each cohort after its own complete pilot validates.
The two MI source cohorts, each sleep decoder, and DEAP are five separate
engineering gates. This replaces the global barrier that left GPUs idle while
the longest pilot finished. Final acceptance still requires all five pilots,
all 556 jobs and the full 72-stratum table; no scientific inclusion rule changes.

`tools/schedule_snr_progressive.py` is deployed separately under `scheduler_r4/`.
It launches the unchanged `code_r3` workers with the unchanged R3 registry and
`run_r3` outputs, preserving completed work and active pilots. The legacy queue
acknowledged `STOP_AFTER_CURRENT` and only drains its remaining original pilots;
it was not restarted and no workers were terminated. Its eventual
`Stage incomplete; no cells excluded` stop is expected during handoff, provided
`progressive_status.json` is healthy. The supplementary scheduler acquires the
original queue lock once the legacy coordinator exits and produces the final
standard report itself.

Authoritative current status: `run_r3/progressive_status.json`; failures:
`run_r3/progressive_failed.json`; log: `scheduler_r4/scheduler.log`.
It counts original and newly launched workers together, fills the least occupied
GPU first, caps each GPU at three workers, preserves startup/memory/disk reserves,
and stops new dispatch on a worker validation failure. To drain it deliberately,
create `run_r3/STOP_PROGRESSIVE_AFTER_CURRENT`. Do not restart it blindly while
workers remain alive. The Codex heartbeat is paused at the user's request;
the server scheduler runs independently without model tokens.

## Authorized scheduling revision (2026-11-05, 22:50 Asia/Shanghai)

The user explicitly authorized starting on all four GPUs without waiting for
`11_Network_EEGDN` completion or its audit. Deployment `code_r3`, registry
`asset_registry_r3.json`, and `run_r3` implement that instruction. The old
waiting coordinators were stopped only after verifying that they had no active
workers; `code_r2`, `run_r1` and their logs remain intact.

Pass `--start-authorization "$EXPERIMENT/start_authorization_r3.json"` to
`queue_snr` to apply this recorded override. It must contain action
`start_without_external_gate`, the exact registry SHA256 and the user's
instruction. It waives external completion, idle observations and external
process dispatch blocking; external processes are still recorded and are not
terminated. GPU/host memory and disk thresholds, five complete pilots,
failure handling and the three-worker-per-GPU limit remain in force.

The 556 jobs, all asset hashes and the scientific specification are identical
to R2. Only queue scheduling and its authorization test changed. Eleven CPU
tests pass locally and on the server. The R3 registry SHA256 is
`d0160eef78a6093fc2ef0f1e417dd4bf78779845ca28b6bc4a8ae99ef688df91`.
The default gate described below still applies when no authorization is given.

## Scope

* Reuse −5 and 0 dB metrics, clean anchors and clean-preservation controls.
* Evaluate only −7, −6, −4, −3, −2, −1, +1 and +2 dB.
* MI: 77 splits × two disjoint source cohorts (two plus three denoisers), two
  decoders and P1/P2/P3. The old directory suffix `5den` contains the three
  additional models; both directories are required.
* Sleep: 191 splits × two decoders, five neural denoisers, generic/residual
  interfaces and P1/P2/P3. Retain decoder-specific alpha and batch parity.
* DEAP: 20 subjects × four families × three seeds × six existing training arms;
  reuse all 7,200 fold checkpoints. Three neural denoisers plus WaveletBayes.
* Identity is a standalone P1/P2 system. A P3 decoder on raw noisy EEG is its
  matched deployment ablation, not a new universal Identity model.
* WaveletBayes uses P1/P2 in MI/sleep and existing P1/P2/P3 models in DEAP.
  Exploratory legacy emotion/SEED/FACED branches are not silently added.

No optimizer, fit, validation selection or test-driven exclusion is executed.
Models trained on the historical SNR distribution remain trained on that
distribution; this experiment measures their response across ten test SNRs.

## Preparation and start

Run in the existing server environment. The inventory discovers historical
assets under `PROJECT_ROOT`, verifies source code, and stores file references
and hashes rather than copying historical directories. The earlier matched
DEAP registry supplies its existing external source-data root.

```bash
python -m unittest benchmark_v1.test_snr_extension benchmark_v1.test_queue_resources
python -m benchmark_v1.inventory_snr --project-root "$PROJECT_ROOT" --output "$EXPERIMENT/asset_registry.json"
python -m benchmark_v1.queue_snr --registry "$EXPERIMENT/asset_registry.json" --run "$EXPERIMENT/run_r1" --workers-per-gpu 3
```

The queue is finite, restartable and protected by a process lock. It first waits
for the `11_Network_EEGDN/runs/tccr_ablation_nineseed_v1_20261105` completion record,
matching independent audit digest and `integrity_passed`. Failure markers,
active project processes or non-idle GPUs block launch. Two idle observations
at least 60 seconds apart are required. It then runs five complete engineering
pilot jobs; all must pass before the full 556-job queue. Accepted pilot outputs
count toward the full run. Start it detached on the server to survive SSH loss.

Up to three workers per GPU are admitted with startup reservations, at least
3,000 MiB free GPU memory and 20,000 MiB available host memory at admission.
The queue reserves 300 GiB free disk and pauses new dispatch when the other
project becomes active again. Four worker failures stop further dispatch and
drain active workers. No failed cell is excluded. `STOP_AFTER_CURRENT` in the
run directory stops new jobs without killing active experiments.

## Pairing and storage

Each worker verifies source/weight hashes, old clean predictions, −5/0 dB
contamination hashes and 0 dB denoised waveform hashes. MI/sleep preserve their
original zero-dB noise scaling and resampling order. DEAP uses `inject_dB` with
the original seeds and arithmetic. Test partitions never enter training.

MI/sleep waveforms stay in RAM. DEAP caches only the 160 newly needed test
arrays per active subject (~5.51 GB), shares them across all 72 decoder arms,
and retires only those registered `.npy` files after validating saved logits
and metrics. At most twelve active subjects means ~66.1 GB of waveform caches;
no clean/train/validation cache, dataset or checkpoint is copied. Cache hashes,
retirement receipts, model predictions and results remain. A partial worker
resumes its own unchanged outputs.

## Acceptance and reporting

```bash
python -m benchmark_v1.report_snr --registry "$EXPERIMENT/asset_registry.json" --run "$EXPERIMENT/run_r1"
```

The queue calls this automatically. `acceptance.json` requires all 556 jobs and
72 task/dataset/split/decoder/protocol/interface strata. Outputs include
`standard_report/standard_cells.csv`, `standard_results.csv`,
`independent_units.csv`, `deap_seed_cells.csv` and `signal_cells.json`.
SNR origin is explicit (`reused` or `new`). Identical MI baseline duplicates
must agree before deduplication. DEAP seeds are averaged within subject;
sleep night directions are averaged within person; subject-wise sleep units
remain folds. Rankings and bootstrap intervals are descriptive, with no
cross-task pooling or claim of architecture superiority.

GPU parity is intentionally deferred until the external project finishes.
Passing CPU tests or creating the queue does not certify GPU pilot success.

## Cleanup policy

`tools/audit_benchmark_cleanup.py` deletes only four explicitly identified empty
failed directories and compiled Python bytecode in selected code directories.
It logs each deletion, checks root containment and refuses symlink traversal.
Weights, results, failure diagnostics, datasets, backups and large legacy caches
are preserved. A documented bad experiment does not prove that every file in
its directory has no remaining scientific or reproducibility value.
