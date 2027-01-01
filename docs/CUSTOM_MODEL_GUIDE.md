# Evaluate a custom denoiser

Start with the [working plugin](../examples/evaluate_custom_denoiser.py). Put model initialization in the no-argument constructor of a class that implements the following method.

```python
def denoise(self, x, sfreq, artifact_type=None, channel_names=None, task=None):
    return x.copy()
```

A plain Python class with this signature is sufficient. Use `--plugin file.py:Class` or `--plugin importable.module:Class`. The evaluator imports and executes this code locally. Load only trusted plugins and checkpoints.

## Input contract

Inputs and outputs are finite NumPy float32 arrays with identical shape [batch, channels, time]. Maintain waveform scale and channel order. Pad or crop inside your model and restore the original length. Use `torch.inference_mode()` in a PyTorch plugin, and return a detached CPU array. The plugin controls its own device. The CLI `--device` selects the frozen decoder device. `--batch-size` bounds each inference call, default 64.

| Cohort | task | Channels | Samples per trial | Plugin Hz |
|---|---|---:|---:|---:|
| bcic_iv_2a | mi | 22 | 1024 | 256 |
| openbmi | mi | 20 | 1024 | 256 |
| deap | emotion | 28 | 7680 | 128 |
| mass_ss3 | sleep | 1 | 7680 | 256 |
| ssvep_benchmark | ssvep | 9 | 1536 | 256 |
| ssvep_beta | ssvep | 9 | 768 or 1024 | 256 |

Sleep uses a 100 Hz decoder. Epochs are resampled to 256 Hz for denoising and back to 100 Hz for scoring. DEAP uses continuous 60-second trials, followed by fifteen four-second decoder windows. The two MI decoders use the 0.5–3.5 s interval. SSVEP decoders crop internally.

## Zero-shot and oracle runs

```sh
ted-bench evaluate --plugin my_model.py:MyDenoiser --cohort all --mode zeroshot --track blind --decoders p1,p2 --output runs/blind
ted-bench evaluate --plugin my_model.py:MyDenoiser --cohort deap --track oracle --decoders p1 --output runs/oracle
ted-bench report --input runs/blind --output reports/blind
```

Use a fresh output directory for every run. Zero-shot never calls fit. In Blind mode the evaluator always passes Python None as artifact_type, including for the clean control and mixed noise. Never infer labels from evaluation order, modify weights during evaluation or use held-out labels. In Oracle mode contaminated trials carry EOG, EMG, ECG, motion or EOG+EMG. The clean control still receives None.

The default grid contains ten single-artifact SNRs from −7 through +2 dB and four composite SNRs (−5, −2, 0, +2 dB). Use `--snr-grid=-5,0,2` to shorten single-artifact sweeps during debugging. Use `--limit-units 2` to restrict each cohort to its first two units. Synthetic mode defaults to one unit per cohort, with two trials, synthetic noise and fixed projection probes. Increase the limit to exercise extra units, including long BETA trials.

## Optional Track 2 plugin fitting

```sh
ted-bench evaluate --mode track2-finetune --plugin examples/evaluate_custom_denoiser.py:MyCustomDenoiser --cohort mass_ss3 --output runs/sleep-ft
```

Implement `fit(self, train_noisy, train_clean, sfreq)` and update the instance in place. No target labels or test artifact indices enter fit. Each partition gets a new instance and one fit call. The fitted instance is reused across its held-out units. Initialize your pretrained weights in the constructor. Persist checkpoints in plugin code if required. Decoder weights stay frozen.

| Target | Source for plugin fit |
|---|---|
| BCIC | Session 1 of the other eight participants |
| OpenBMI | Session 1 outside the held-out stride-five subject group |
| DEAP | Other four contiguous groups of the 20 evaluation IDs |
| MASS SS3 | Sleep-EDF-78, shared across the 15 odd MASS folds |
| Benchmark | BETA training blocks |
| BETA | Benchmark training blocks |

The default hook samples four 512-point multichannel windows per source unit, with train-bank corruptions and seeded SNRs. A Sleep source unit is a Sleep-EDF fold with up to 64 epochs sampled before window selection. Sleep uses 0.3–40 Hz filtering and in-band AC standard deviations for training, recorded as `sleep_train_inband_rms=true`. Evaluation calibrates after the round trip to 100 Hz. SSVEP tests normalize artifact power in 8–80 Hz.

This hook implements the cross-subject and cross-dataset partitions. It does not reproduce the original models' optimizer schedules, clean regularization, sampling budgets or checkpoint selection. Shards mark `evaluation_mode=track2_finetune` and `strict_paper_recipe=false`. Treat a Track 2 rank as a reference comparison only. See the [reference tables](REFERENCE_RESULTS.md) for coverage by cohort.

## Read the results

Each cohort/unit JSON contains scores, conditions, elapsed time, clean inference milliseconds per trial, parameter count when exposed, and training provenance. Supply `count_parameters()` if the plugin is not a torch module.

* P1 and P2 scores average their respective frozen decoder panel. MI uses EEGNetRef and IFNet. DEAP averages the two endpoints, TSception and DeepConvNet, seeds and held-out folds. Sleep pools each fold's two participants before macro-F1 and averages AttnSleep and DeepSleepNet. SSVEP uses CNNFormer plus SSVEPformer for P1 and CNNFormer for P2. FBCCA is an auxiliary ninth decoder outside this deep panel.
* MI and SSVEP use balanced accuracy. Sleep and DEAP use macro-F1. The report averages single conditions and then equally weights subjects or folds. TUG equals denoised minus noisy score in percentage points. CGR equals 100 × TUG / (clean − noisy), undefined for a zero gap. Δclean is processed clean minus clean. Composite TUG is separate.
* Signal summaries use channelwise temporal correlation, error RMS relative to clean RMS, and output minus input SNR in dB. SSVEP uses 6–90 Hz signal views. The deterministic subsample caps are 32 trials for MI and SSVEP, 16 for DEAP and 120 epochs for Sleep.
* The comparison CSV and JSON keep 22 reference slots per panel, including unavailable cells. Rankings use descending TUG rounded to two decimals with mean ranks for ties. Only complete default-grid runs receive a custom reference rank where the selected deep track exists. The Blind panel has no matched MASS results. Classical rows are shared across tracks. A summary JSON contains the custom results alone.
* Use separate directories for each plugin, mode, track and grid. The reporter rejects mixed runs, duplicate units and missing conditions. Never merge synthetic diagnostics into paper results.

### Filter the comparison CSV and JSON

Use `row_source=custom_run` for the plugin’s measurements and `row_source=paper_reference` for the 22 reference slots in each panel. Use `n_units` to check coverage. Empty reference slots have zero units and no score.

`run_synthetic` describes the run that produced the report. `synthetic` describes the individual row. In a synthetic smoke test, only the custom rows have `synthetic=true`. Reference rows retain the paper’s source and have no plugin hash. The `source` column identifies the reference track or classical baseline group. The summary JSON contains only custom rows.
