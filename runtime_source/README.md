# EEG Denoising Benchmark

This repository evaluates EEG denoisers by both signal reconstruction and
subject-independent downstream decoding. `run_benchmark_v2.py` preserves the
fixed-clean decoder experiment; `run_benchmark_v3.py` is the validated entry
point for the three-protocol motor-imagery benchmark. Task branches:
emotion (SEED/SEED-IV), SSVEP, and sleep staging — see
[README_sleep_branch.md](README_sleep_branch.md) for the sleep (Sleep-EDF-78 /
MASS-SS3, DeepSleepNet / AttnSleep) branch.

## Validity rules

- Artifact epochs are split exactly as in checkpoint training. Benchmark
  corruption uses only the held-out artifact test partition.
- Cross-validation is subject-independent. Sleep-EDFx nights belonging to the
  same physical participant are always kept in the same fold.
- BCI Competition IV-2a classifiers receive complete 4-second trials at 256 Hz
  (1024 samples). Denoisers process 512-point windows with 50% overlap and
  reconstruct the complete trial by normalized constant-power overlap-add.
- OpenBMI MI uses only the labelled offline-training phase from both sessions.
  Five deterministic subject-group folds keep both sessions of every participant
  entirely on the train or test side. Complete 4-second trials are resampled
  from 1000 Hz to 256 Hz before the same overlap-add denoising protocol.
- CHB-MIT uses the 18-channel shared montage and bounded deterministic sampling:
  every seizure window is retained, while non-seizure windows are sampled.
- EOG, EMG, ECG, motion and PLI use distinct spatial generators based on real
  electrode labels. Each trial has its own topography, reused across all SNRs.
- Longer artifact sequences use only 512-point source epochs, joined with a
  random 12.5--37.5% overlap and constant-power cross-fade.
- Task-global fine-tuned denoisers and legacy Protocol B are disabled because
  they do not provide a leakage-safe fold contract.

The known artifact type is an intentional controlled variable: this is an
artifact-specific (oracle-type) denoiser benchmark, not a blind deployment
pipeline. Existing schema-v2 results must not be mixed with schema-v3 results.

## Motor-imagery v3 protocols

Every fold contains three downstream protocols:

1. `frozen_clean`: decoder trained only on clean training subjects.
2. `noise_augmented`: decoder trained on a fixed-size balanced 50/50 mixture of
   clean and corrupted trials.
3. `denoiser_aware`: decoder trained on a fixed-size 50/50 mixture of clean and
   corresponding denoiser output, using training-partition artifacts only.

Model selection holds out a complete training subject and restores the best
validation checkpoint. For each fold/condition, corruption and every denoised
array are materialized once in memory, hashed with SHA-256, then read by all
decoders. This prevents classifier-specific resampling from becoming a hidden
confound.

## Environment

```bash
conda activate ylhan
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Run

Quick end-to-end check:

```bash
python -u run_benchmark_v2.py --task mi_bci --gpu 0 --smoke_test \
  --classifier CSP_LDA --denoisers FCNN --noise_types EOG --snr 0
```

OpenBMI MI smoke test:

```bash
python -u run_benchmark_v2.py --task openbmi_mi --gpu 3 --smoke_test \
  --classifier CSP_LDA --denoisers FCNN --noise_types EOG --snr 0
```

Three-protocol MI smoke tests:

```bash
python -u run_benchmark_v3.py --task mi_bci --gpu 0 --smoke-test
python -u run_benchmark_v3.py --task openbmi_mi --gpu 0 --smoke-test
```

Formal v3 runs should use a new immutable run id. The full matrix is much more
expensive than v2 because each classifier is trained once for clean/noise
augmentation and once per denoiser-aware pipeline:

```bash
python -u run_benchmark_v3.py --task openbmi_mi --gpu 0 --snr-all \
  --run-id openbmi_v3_001
```

Full OpenBMI MI benchmark on two GPUs:

```bash
bash launch_openbmi_mi.sh
```

Full fixed-classifier benchmark:

```bash
bash launch_benchmark_only.sh
```

V2 writes beneath `results/`; v3 writes beneath
`results_v3/<task>/<run_id>/`. JSON files are written atomically and contain
artifact partition metadata, exact corruption seeds and output hashes.
