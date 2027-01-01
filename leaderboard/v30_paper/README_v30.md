# TED-Bench reference data

**TED-Bench: Evaluating the Effects of EEG Denoising on Downstream Decoding**

Start with the [reference tables](../../docs/REFERENCE_RESULTS.md) for a comparison of all 22 methods. To evaluate a new model, follow the [custom model guide](../../docs/CUSTOM_MODEL_GUIDE.md). The files in this directory contain aggregate results and coverage information.

## Select a comparison

| Question | Table to use | How to read it |
|---|---|---|
| How does a method affect decoding? | Summary across methods | Select a cohort, decoder protocol and evaluation track. Check `n_units` against `target_units`. |
| How does it rank across cohorts? | Rank and clean-gap recovery | Use the six-cohort panel for the main comparison. The five-cohort sensitivity analysis omits BETA. |
| Does the artifact label matter? | Blind versus Oracle | Compare results only where both tracks use compatible evaluation units and calibration. |
| Does performance depend on noise level? | Per-artifact results and SNR curves | The single-artifact curves average four artifact types at each SNR. Composite noise is reported separately. |
| How much computation is required? | Efficiency | Compare the time per trial and per second of EEG. For SSVEP, distinguish the scoring window from the full denoised signal. |
| Which results are missing? | [Coverage manifest](manifest_completeness.csv) | `actual_shards` counts available files. `n_units` counts units that passed validation. Inspect `missing_units` and `issues` before pooling. |

**Blind** uses one source checkpoint without artifact labels. **Oracle** uses the known artifact class. **Track 2** fine-tunes the denoiser on separate training data. The main ranking compares Track 2 with classical baselines. P1 uses clean-trained decoders and P2 uses noise-augmented decoders. Both remain frozen during evaluation.

## Cohorts and decoder panels

| Cohort | Units | Score and decoder panel |
|---|---:|---|
| BCIC-IV-2a | 9 participants | Cross-session balanced accuracy with EEGNetRef and IFNet |
| OpenBMI | 54 participants | Cross-session balanced accuracy with EEGNetRef and IFNet |
| DEAP | 20 participants | Macro-F1 for arousal and valence with TSception and DeepConvNet |
| MASS SS3 | 15 folds | Five-class macro-F1 with AttnSleep and DeepSleepNet |
| Benchmark-40 | 35 participants | Balanced accuracy with the SSVEP panel |
| BETA-40 | 70 participants | Balanced accuracy with the SSVEP panel |

For sleep, use the 15 odd folds from 01 through 29. Calibration uses the 100 Hz decoder input. Pool the two participants’ confusion counts within a fold before computing macro-F1. The separate five-fold Blind analysis uses different calibration and cannot fill gaps in this panel.

For SSVEP, the primary P1 panel averages CNNFormer and SSVEPformer. The extended panel adds FBCCA. Both P2 panels use CNNFormer alone. For a comparison that holds decoder architecture fixed, use the matched CNNFormer table. Do not count the two P2 panels twice.

## Scores and uncertainty

1. Average decoder scores within each evaluation unit. For single artifacts, give equal weight to all 40 combinations of EOG, EMG, ECG and motion at integer SNRs from −7 to +2 dB. Evaluate EOG + EMG separately at −5, −2, 0 and +2 dB.
2. Weight participants or folds equally. Task utility gain (`gain_pp`) is the denoised score minus the noisy score in percentage points. Clean preservation (`clean_pres_pp`) is the processed clean score minus the original clean score. Clean-gap recovery is 100 × gain divided by the clean-to-noisy gap.
3. Rank by descending gain within each cohort using the reported two-decimal scores. Ties share the mean rank. Average over available cohorts and check `missing_datasets`. The Friedman test includes only methods with complete coverage.

Paired gains use 95% percentile bootstrap intervals with 5,000 resamples and seed 42. The two-sided Wilcoxon test excludes absolute differences up to 1e−12 and assigns a p-value of 1 when fewer than five nonzero differences remain. Holm correction applies within each task, protocol and track, with Track 2 and classical methods grouped together.

## Coverage limits

Blank cells indicate unavailable or inapplicable measurements. All 19 fine-tuned models cover all six cohorts. Classical methods have no matched BETA panel, and ASR is unavailable for single-channel sleep. Only six deep models have BETA Blind and Oracle results. EEGDfus is excluded from the matched Blind comparison. Some DEAP comparisons have different participant coverage across tracks. Treat these as descriptive comparisons unless the participant sets match.
