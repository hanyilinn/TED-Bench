# TED-Bench: A Unified Task-Oriented Benchmark for Evaluating EEG Denoising in Downstream Decoding

**TED-Bench** (formerly `MTB-EEG`; software release `v2.1`, Python package `mtb_eeg`) is a unified, leakage-safe, task-oriented benchmark for evaluating published and custom EEG denoising models on **real downstream BCI and clinical decoding performance** across four physiologically orthogonal paradigms / **five public datasets (123 independent units)**, **9 canonical frozen decoders**, **4 held-out physiological artifact families** (`EOG`, `EMG`, `ECG`, `motion`) across the **10-point EEGdenoiseNet SNR grid (`-7` to `+2 dB`)**, clean-EEG preservation controls (`ΔClean`), blind composite `EOG+EMG` stress (`-5, -2, 0, +2 dB`), **2 symmetric evaluation tracks** (`Track 1` Zero-Shot Pretrained vs. `Track 2` Cross-Subject CleanReg Fine-Tuned), **2 frozen-decoder protocols** (`P1` Frozen-Clean & `P2` Noise-Augmented), and **18 published denoising methods** (3 classical/spatial baselines + 14 single-channel 1D neural networks spanning 2021–2026 + multi-channel spatial reference `DenoFlow-MC`) across **3,931/3,931 (100.0%) complete shards**.

> **Repository**: https://github.com/hanyilinn/TED-Bench

| Paradigm | Dataset (Transfer) | Units ($N$) | Montage / Rate | Frozen Decoders (`P1` & `P2`) | Primary Metric | Spectral Regime |
|---|---|---:|---|---|---|---|
| **Motor Imagery (MI)** | BCIC-IV-2a (`S1 → S2`) | 9 subj. | 22 ch / 256 Hz | `EEGNet`, `IFNet` | Balanced Acc. (4-cls) | Mu / Beta ERD/ERS (4–40 Hz) |
| **Motor Imagery (MI)** | OpenBMI MI (`S1 → S2`) | 54 subj. | 20 ch / 256 Hz | `EEGNet`, `IFNet` | Balanced Acc. (2-cls) | Sensorimotor Mu / Beta (4–40 Hz) |
| **Emotion Recognition** | DEAP (5-fold CV) | 20 subj. | 28 ch / 128 Hz | `TSception`, `DeepConvNet` | Macro-F1 (Valence / Arousal) | Broadband Spatiotemporal (4–45 Hz) |
| **Sleep Staging** | Sleep-EDF-78 → MASS-SS3 | 5 folds | 1 ch / 100 Hz | `AttnSleep`, `DeepSleepNet` | Macro-F1 (5-stage) | Slow-Wave Delta / Spindles (0.5–35 Hz) |
| **SSVEP BCI (In-Band)** | BETA-40 → Benchmark-40 | 35 subj. | 9 ch / 250 Hz | `CNN-Former`, `SSVEPformer` (+ `FBCCA`) | Balanced Acc. (40-cls) | Phase-Locked Harmonics (8–80 Hz) |

---

## Verified v2.1 100%-Complete 18-Method Leaderboard (`P1` Frozen-Clean, 10-Point SNR `-7..+2 dB`)

Full unit-paired CSVs, paired statistical inference (`v21_paired_stats.csv`, `v21_signal_task_spearman.csv`), 10-SNR curves, per-artifact matrices, and publication vector figures live in:
- **v2.1 Final CSVs & Report**: [`leaderboard/v21_snr10_final/v21_summary_all.csv`](leaderboard/v21_snr10_final/v21_summary_all.csv), [`v21_snr10_curves.csv`](leaderboard/v21_snr10_final/v21_snr10_curves.csv), [`v21_per_artifact.csv`](leaderboard/v21_snr10_final/v21_per_artifact.csv), [`v21_paired_stats.csv`](leaderboard/v21_snr10_final/v21_paired_stats.csv), [`v21_comprehensive_report.md`](leaderboard/v21_snr10_final/v21_comprehensive_report.md)
- **Single-Command Plugin Evaluator for New Models**: [`scripts/phase9_snr10_v21/evaluate_new_denoiser.py`](scripts/phase9_snr10_v21/evaluate_new_denoiser.py)

```bash
# Benchmark ANY custom EEG denoiser across all 5 datasets on the exact TED-Bench v2.1 10-SNR contract:
PYTHONPATH=src python3 scripts/phase9_snr10_v21/evaluate_new_denoiser.py \
    --plugin path/to/my_denoiser.py:MyDenoiserClass \
    --name MyNewModel \
    --tasks mi,openbmi,emotion,sleep,ssvep \
    --gpu 0 --out-dir runs/custom_eval/MyNewModel
```

| Model | Family | T2 MI-2a | T2 OpenBMI | T2 DEAP | T2 Sleep | T2 SSVEP-Deep | T2 Mean5 Δpp | T2 Clean5 Δpp | T2 P2 Mean5 | T1 ZS Mean5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Clean / Noisy (%)* | *P1 Anchor* | *63.0 / 45.5* | *63.9 / 59.0* | *54.4 / 41.3* | *73.2 / 39.4* | *74.1 / 53.9* | *Drop -17.91* | *0.00* | *—* | *Drop -17.91* |
| **`DenoFlow-MC`** | MultiCh-Flow | **+12.12** | **+3.11** | +7.32 | +19.19 | **+15.71** | **+11.49** | -1.45 | **+4.82** | — |
| **`Diff-ADN`** | 1D-DiffRef. | +8.28 | +2.02 | +9.77 | +19.62 | **+5.07** *(1D)* | **+8.95** *(1D)* | -1.28 | **+3.02** *(1D)* | **+4.44** |
| `DenoFlow-1D` | 1D-Flow | +8.46 *(1D)* | +2.38 *(1D)* | **+11.20** | +21.08 | -2.46 | +8.13 | -3.34 | +1.45 | +2.03 |
| `STAND-Net` | 1D-SNN | +7.94 | +1.91 | +7.60 | +18.25 | +3.43 | +7.83 | -1.86 | +2.57 | -1.89 |
| `GCTNet` | 1D-Hybrid | +7.00 | +1.28 | +10.60 | +21.47 | -2.18 | +7.63 | -3.32 | +1.25 | -9.23 |
| `BandRouteNet` | 1D-BandRt. | +7.96 | +1.78 | +9.65 | +21.38 | -3.46 | +7.46 | -3.32 | +0.56 | +4.02 |
| `EEGIFNet` | 1D-Hybrid | +8.00 | +2.24 | +7.60 | +15.28 | +3.83 | +7.39 | -2.05 | +2.11 | -1.21 |
| `MTGNet` | 2D-Mamba | +6.60 | +1.31 | +11.19 | **+21.82** | -5.22 | +7.14 | -2.92 | -0.69 | -2.41 |
| `ResCNN` | 1D-CNN | +7.00 | +2.04 | +7.82 | +16.16 | +2.66 | +7.14 | -1.59 | +2.47 | -0.21 |
| `SimpleCNN` | 1D-CNN | +6.77 | +1.89 | +6.68 | +16.08 | +2.93 | +6.87 | -1.03 | +2.53 | -1.32 |
| `EEGDiR` | 1D-SSM/RNN | +6.84 | +1.46 | +6.89 | +16.28 | +2.33 | +6.76 | -2.00 | +1.45 | -5.31 |
| `EEGDnet` | 1D-Transf. | +5.60 | +1.57 | +6.52 | +12.56 | +3.69 | +5.99 | -2.01 | +1.01 | +3.08 |
| `DuoCL` | 1D-Hybrid | +5.76 | +0.98 | +3.01 | +19.12 | -2.29 | +5.32 | -5.67 | -0.16 | -11.71 |
| `CT-DCENet` | 1D-Hybrid | +5.53 | +1.18 | +7.15 | +19.31 | -7.08 | +5.22 | -4.70 | -2.19 | -5.68 |
| `ASR` | Spatial | +7.26 | +1.35 | +0.90 | — | +9.90 | +4.85* | -2.60* | +3.68* | — |
| `BandpassNotch` | Classical | +1.64 | +0.53 | +2.90 | +4.77 | +0.44 | +2.06 | **-0.33** | +0.37 | — |
| `WaveletBayes` | Classical | -0.52 | -0.07 | -1.68 | +0.03 | -3.97 | -1.24 | -2.40 | -1.17 | — |
| `EEGDfus` | 1D-Diff. | -6.94 | -2.10 | +5.65 | +3.05 | -28.60 | -5.79 | -13.30 | -9.47 | -5.83 |

---

## Archive: Verified v2.0 Unified 18-Method Dual-Track Leaderboard (Core-3-SNR `{-5, 0, +5} dB`)

Full unit-paired CSVs, per-decoder tables, IEEE booktabs LaTeX tables, vector figures, and the IEEE Transactions manuscript live in:
- **v2.0 Main CSV & Summary**: [`leaderboard/unified_benchmark_v2_all.csv`](leaderboard/unified_benchmark_v2_all.csv), [`leaderboard/unified_benchmark_v2_per_decoder.csv`](leaderboard/unified_benchmark_v2_per_decoder.csv), [`leaderboard/unified_benchmark_v2_summary.md`](leaderboard/unified_benchmark_v2_summary.md)
- **IEEE Booktabs LaTeX Tables**: [`leaderboard/latex_tables_v2.tex`](leaderboard/latex_tables_v2.tex)
- **Publication Vector Figures (`PDF` + `PNG`)**: [`paper/figures_v2/`](paper/figures_v2/) (`fig1_track1_vs_track2_v2`, `fig2_preprocessing_ablation_v2`, `fig3_signal_vs_downstream_v2`, `fig4_efficiency_pareto_v2`)
- **IEEE Transactions Manuscript**: [`paper/main_ieee_trans.tex`](paper/main_ieee_trans.tex) / [`paper/main_ieee_trans.pdf`](paper/main_ieee_trans.pdf)

| Model | Family (Year) | Track 1 MI | Track 1 DEAP | Track 1 Sleep | Track 1 SSVEP Deep | Track 2 MI | Track 2 DEAP | Track 2 Sleep | Track 2 SSVEP Deep | Track 2 4-Task Mean | Track 2 Clean Δ | Track 2 Comp Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BandpassNotch` | Classical | +1.40 | +3.21 | **+3.60** | +0.33 | — | — | — | — | — | — | — |
| `WaveletBayes` | Classical | -0.53 | -2.19 | +0.08 | -4.26 | — | — | — | — | — | — | — |
| `ASR` | Spatial | +5.61 | -0.41 | — | **+7.20** | — | — | — | — | — | — | — |
| `SimpleCNN` | 1D-CNN (2021) | +4.49 | +1.37 | -13.73 | -12.40 | +5.95 | +6.14 | +11.28 | +1.57 | +6.23 | -2.42 | +5.13 |
| `ResCNN` | 1D-CNN (2021) | +5.17 | +1.17 | -12.26 | -8.75 | +6.28 | +7.25 | +12.21 | +0.60 | +6.59 | -3.08 | +5.42 |
| `EEGDnet` | 1D-Transf. (2022) | **+6.28** | +1.52 | -5.10 | -1.80 | +5.60 | +5.85 | +4.45 | +2.49 | +4.60 | -3.96 | +3.19 |
| `EEGIFNet` | 1D-Hybrid (2024) | +5.55 | +2.04 | -22.61 | -5.01 | +6.82 | +6.60 | +10.95 | +0.66 | +6.26 | -3.28 | +5.16 |
| `CT-DCENet` | 1D-Hybrid (2024) | +2.90 | -0.73 | -26.34 | -18.27 | +3.51 | +6.30 | +11.27 | -3.01 | +4.52 | -5.91 | +2.44 |
| `DuoCL` | 1D-Hybrid (2024) | -3.71 | -2.76 | -28.57 | -38.01 | +4.54 | +0.67 | +6.87 | -6.02 | +1.52 | -9.65 | +0.30 |
| `GCTNet` | 1D-Hybrid (2023) | -1.74 | -1.04 | -33.53 | -23.49 | +6.00 | +9.71 | +14.33 | -1.61 | +7.11 | -3.86 | +6.22 |
| `EEGDiR` | 1D-SSM/RNN (2024) | +3.03 | +0.55 | -32.51 | -10.59 | +5.93 | +6.05 | +8.42 | +0.71 | +5.28 | -3.80 | +4.03 |
| `EEGDfus` | 1D-Diff. (2025) | +1.13 | +2.05 | -31.26 | -12.19 | -8.97 | +5.01 | -3.43 | -26.35 | -8.44 | -15.55 | -6.71 |
| `STAND-Net` | 1D-SNN (2026) | +5.99 | +2.23 | -27.39 | -4.74 | +6.97 | +7.20 | +12.20 | +2.62 | +7.25 | -2.82 | +6.06 |
| `BandRouteNet` | 1D-BandRt. (2026) | +5.33 | +3.55 | -2.56 | -0.92 | +6.89 | +8.93 | +15.18 | -2.04 | +7.24 | -3.76 | +5.58 |
| `DenoFlow-1D` | 1D-Flow (2026) | +4.91 | +3.35 | -9.04 | -3.28 | +6.68 | **+10.36** | +16.44 | -3.57 | +7.48 | -3.83 | +6.36 |
| **`Diff-ADN`** | 1D-DiffRef. (2026) | +6.12 | **+4.02** | -2.63 | +0.03 | **+7.14** *(1D)* | +8.67 | +13.59 | **+4.13** *(1D)* | **+8.38** *(1D)* | **-1.90** *(1D)* | **+6.93** *(1D)* |
| `MTGNet` | 2D-STFT Mamba (2026) | +2.90 | +2.59 | -28.02 | -3.38 | +5.24 | +10.31 | **+16.94** | -5.13 | +6.84 | -2.84 | +5.87 |
| **`DenoFlow-MC`** | MC-Flow (2026) | — | — | — | — | **+9.07** | +5.32 | +15.02 | **+12.06** | **+10.37** | **-1.85** | **+7.39** |

---

## Why TED-Bench?

Conventional EEG denoising benchmarks evaluate models solely on signal reconstruction (`RRMSE`, `CC`, `ΔSNR`) on synthetic mixtures. **TED-Bench** measures the full four-layer picture with unit-level pairing (no pseudoreplication), 5,000× cluster bootstrap 95% CIs, and Holm-Bonferroni corrected Wilcoxon tests:

1. **Layer 1 — Same-Domain Signal Quality & Removal Faithfulness**: `RRMSE`, `CC`, measured `SNR_in`/`SNR_out`, `ΔSNR`, per-band log-PSD distortion (`delta`, `theta`, `alpha`, `beta`, `low_gamma`), plus **Removal Faithfulness & Spectral Attribution diagnostics** (`TriX DS/FS`, Artifact Gain Error `AGE`, Conditional Neural Leakage `CNL` & task-band complex-spectral `CNL_band`, Clean Norm Leakage, and corrected black-box `BAC`) aligned to each decoder's input sampling domain.
2. **Layer 2 — Downstream Task Performance** across **three deployment protocols**:
   - **P1 (`frozen_clean`)**: Clean-trained fixed decoder (plug-and-play test-time denoising).
   - **P2 (`noise_augmented`)**: Noise-augmented fixed decoder (testing whether denoising adds value over robust training).
   - **P3 (`denoiser_aware`)**: Decoder co-trained with the denoiser in the loop.
3. **Layer 3 — Utility & Safety Estimands**: `corruption_loss`, `plugin_gain`, `system_gain_vs_frozen`, **`clean_preservation_gain`** (damage inflicted on artifact-free EEG), `remaining_gap`, `recovery_fraction`, and `negative_gain_unit_fraction`.
4. **Layer 4 — Deployment Efficiency & Realism Stress Tests**: Parameter count, inference latency (ms/trial), real-time factor, peak GPU memory, causality, plus **composite multi-artifact (`EOG+EMG`)** and **oracle-mismatch** stress tests.

---

## Verified v1.0 Benchmark Highlights

Full unit-paired CSV tables, Markdown leaderboards, IEEE booktabs LaTeX tables, and publication-ready vector figures live under [`leaderboard/`](leaderboard/):
- Official Markdown Leaderboard: [`leaderboard/leaderboard_v1.md`](leaderboard/leaderboard_v1.md)
- IEEE LaTeX Tables: [`leaderboard/latex_tables_v1.tex`](leaderboard/latex_tables_v1.tex)
- Raw Aggregated CSVs: [`standard_results_v1.csv`](leaderboard/standard_results_v1.csv), [`core3snr_results_v1.csv`](leaderboard/core3snr_results_v1.csv), [`per_snr_results_v1.csv`](leaderboard/per_snr_results_v1.csv), [`stress_test_results_v1.csv`](leaderboard/stress_test_results_v1.csv), [`signal_results_v1.csv`](leaderboard/signal_results_v1.csv), [`efficiency_benchmark.csv`](leaderboard/efficiency_benchmark.csv)
- Publication Vector Figures (`PDF` + `PNG`): [`leaderboard/paper_assets/`](leaderboard/paper_assets/) (`fig2_signal_vs_downstream`, `fig3_snr_dose_response`, `fig4_clean_preservation_and_stress`, `fig5_efficiency_pareto`, `fig6_ssvep_mechanism_and_denoflow`, `fig7_trix_proxy_failure_and_cnl`, `fig8_bandroutenet_vs_denoflow_regime_map`, `fig9_safegate_and_spatial_bandflow`)
- Paper Framing & Statistical Guidelines: [`docs/PAPER_FRAMING_GUIDE.md`](docs/PAPER_FRAMING_GUIDE.md)

### 1. Cross-Task Plug-and-Play (P1, `-7..+2 dB` 10-SNR Mean Across Strata)

| Task (Metric) | Clean | Noisy (`Identity`) | Best Neural (P1) | Best Classical/Spatial (P1) | Key Takeaway |
|---|---:|---:|---|---|---|
| **Emotion (DEAP, Macro-F1)** | 57.80% | 46.62% | **`ResCNN`: 53.98% (`+7.35 pp`, clean `−0.21 pp`)** | `BandpassNotch`: 51.38% (`+4.76 pp`) | Broadband neural denoisers excel; `ASR` (`−0.30 pp`) & `WaveletBayes` (`−1.44 pp`) underperform |
| **Motor Imagery (Balanced Acc)** | 61.16% | 46.75% | **`EEGDnet`: 52.12% (`+5.36 pp`, clean `−2.86 pp`)** | `ASR`: 50.68% (`+3.93 pp`, clean `−0.18 pp`) | Neural denoisers lead P1; spatial `ASR` achieves strong utility with near-zero clean distortion |
| **Sleep — Generic (Macro-F1)** | 67.59% | 40.70% | `EEGDnet`: 32.31% (`−8.40 pp`, clean `−31.05 pp`) | **`BandpassNotch`: 42.38% (`+1.68 pp`)** | Generic neural denoising destroys slow-wave/spindle morphology (`−8.40` to `−21.17 pp`) |
| **Sleep — Residual Blend** | 67.59% | 40.70% | **`ResCNN`: 47.54% (`+4.27 pp`, α=0.2) / 42.87% (`+4.75 pp`, α=0.5)** | `BandpassNotch` (generic): 42.38% | Lightweight residual interface rescues every neural model & slashes clean distortion (`−32.78 pp -> −0.53 pp`) |
| **SSVEP (40-class Balanced Acc)** | 62.19% | 57.04% | `EEGDnet`: 49.79% (`−7.26 pp`, clean `−9.84 pp`) | **`BandpassNotch`: 57.09% (`+0.05 pp`, clean `−0.04 pp`)** | Neural denoisers attenuate narrowband steady-state harmonics (`−7.26` to `−20.36 pp`) |

*Protocol comparison (`-7..+2 dB`)*:
- **MI**: `P1` best `EEGDnet` (`52.12%`) -> `P2` best **`ASR` (`53.83%`, `Identity = 52.41%`)** -> `P3` best **`EEGDnet` (`54.49%`, `+7.74 pp` vs P1 noisy)**.
- **Sleep**: `P1` generic best `BandpassNotch` (`42.38%`) -> `P2` **`Identity` (`55.12%`, `+14.41 pp`)** -> `P3` best **`EEGDnet` (`55.52%`, `+14.82 pp`)**.
- **Emotion (DEAP)**: `P1` best **`ResCNN` (`53.98%`, `+7.35 pp`)** outperforms `P2` (`52.47%`) and `P3` (`52.34%`).

### 2. 16-Model Core-SNR (`-5, 0, +5 dB`) & Efficiency Pareto Frontier (MI, P1)

| Rank | Model | Family | MI Latency (ms/trial) | MI P1 System Score | MI P1 Plugin Gain |
|---:|---|---|---:|---:|---:|
| 1 | **`EEGDnet`** | Neural | 1.57 | **53.37%** | **+4.80 pp** |
| 2 | **`ResCNN`** | Neural | 2.27 | 53.07% | +4.51 pp |
| 3 | **`SimpleCNN`** | Neural | **1.07** | 52.94% | +4.37 pp |
| 4 | **`EEGIFNet`** | Neural | 1.19 | 52.72% | +4.15 pp |
| 5 | `ComplexCNN` | Neural | 2.42 | 52.70% | +4.13 pp |
| 6 | `CT_DCENet` | Neural | 6.17 | 52.00% | +3.43 pp |
| 7 | **`ASR`** *(blind)* | Classical/Spatial | 1.91 | 51.89% | +3.32 pp |
| 8 | `EEGDiR` | Neural | 3.07 | 50.91% | +2.34 pp |
| 9 | `BandpassNotch` *(blind)* | Classical | 1.42 | 50.85% | +2.28 pp |
| 10 | `GCTNet` | Neural | 7.32 | 50.76% | +2.19 pp |
| 11 | `DuoCL` | Neural | 1.62 | 49.70% | +1.13 pp |
| 12 | `Identity` | Reference | 0.04 | 48.57% | +0.00 pp |
| 13 | `WaveletBayes` *(blind)* | Classical | 1.09 | 48.53% | −0.04 pp |
| 14 | `ICA_ICLabel` *(blind)* | Classical/Spatial | 21,217.25 | 48.53% | −0.04 pp |
| 15 | `FCNN` | Neural | 0.48 | 47.57% | −1.00 pp |
| 16 | `NovelCNN` | Neural | 2.79 | 42.64% | −5.93 pp |

### 3. Realism Stress Tests: Composite Multi-Artifact (`EOG+EMG`) & Oracle Mismatch (P1 Mean Gain Across All 4 Tasks)

| Method | Composite `EOG+EMG` | Mismatch (`trueEMG` / `ckptEOG`) | Mismatch (`trueEOG` / `ckptEMG`) |
|---|---:|---:|---:|
| **`ASR`** *(blind spatial)* | **+2.47 pp** | +2.58 pp | **+4.16 pp** |
| **`BandpassNotch`** *(blind spectral)* | +1.59 pp | **+2.68 pp** | +1.81 pp |
| `Identity` | +0.00 pp | +0.00 pp | +0.00 pp |
| `WaveletBayes` *(blind)* | −3.57 pp | −2.34 pp | −5.33 pp |
| `EEGDnet` (`ckpt_EOG` / `ckpt_EMG`) | −4.04 / −7.82 pp | −7.79 / −9.06 pp | −3.44 / −11.09 pp |
| `EEGDnet` (`EOG_then_EMG` chain) | −9.61 pp | — | — |
| `ResCNN` (`ckpt_EOG` / `ckpt_EMG` / chain) | −11.09 / −9.05 / −16.75 pp | −14.96 / −9.85 pp | −8.07 / −12.51 pp |
| `CT_DCENet` (`ckpt_EOG` / `ckpt_EMG` / chain) | −11.05 / −17.73 / −21.82 pp | −14.07 / −18.76 pp | −11.33 / −22.83 pp |

> **Core Finding**: Blind classical/spatial baselines (`ASR`, `BandpassNotch`) remain **strictly positive across all realistic multi-artifact and mismatch regimes**, whereas every oracle-trained neural denoiser turns **negative** under composite or mismatched artifacts — and sequential `EOG_then_EMG` chaining compounds distortion further.

### 4. Phase-3 Mechanistic Audit & First-Principles Blind `DenoFlow` Cure

Auditing MTB-EEG v1.0 against *DenoFlow* (He, Wang & Wu, *Knowledge-Based Systems* 2027, `wzwvv/DenoFlow`) uncovered both the physical cause of zero-shot SSVEP harmonic erasure (1D single-channel `1/f` MSE attenuates `2f0/3f0/4f0` down to `41%/13%`) and broadband out-of-band SNR dilution (under true in-band `[8–80 Hz]` calibration, spatial `ASR` already achieves `+10.11 / +8.97 pp` on `ssvep_bench`). Implementing a general-purpose **multi-channel blind Rectified-Flow denoiser with GroupNorm, trial-global RMS scaling, identity-initialized velocity head, and label-free frequency-balanced complex-spectral loss** ([`src/mtb_eeg/denoiser/denoflow.py`](src/mtb_eeg/denoiser/denoflow.py)) resolves these failure modes across **SSVEP, MI, and Sleep** under strict zero-subject-leakage evaluation (full tables in [`leaderboard/phase3_summary_v1.md`](leaderboard/phase3_summary_v1.md), [`ssvep_denoflow_ablation_v1.csv`](leaderboard/ssvep_denoflow_ablation_v1.csv), [`denoflow_cross_task_v1.csv`](leaderboard/denoflow_cross_task_v1.csv), and [`fig6_ssvep_mechanism_and_denoflow.pdf`](leaderboard/paper_assets/fig6_ssvep_mechanism_and_denoflow.pdf)):

| Cross-Subject / Cross-Dataset Benchmark (Strict Zero Target-Subject Leakage, P1) | v1.0 Best Generic Neural (`EEGDnet`, Oracle) | Blind `DenoFlow-ComplexSpec` (0 Labels, No α-Hack) | `DenoFlow` Clean Δ | `DenoFlow` Composite `EOG+EMG` |
|---|---:|---:|---:|---:|
| **SSVEP-Bench (`beta → bench`, 35 subj, In-Band `[8–80 Hz]`)** — `CNNFormer` / `SSVEPformer` | −1.96 / −3.67 pp | **`+17.84` / `+13.16 pp`** (`V4 +CLS`: **`+18.55` / `+13.67 pp`**) | **−0.50 / −0.14 pp** (`V4`: **−0.14 / 0.00 pp**) | **`+8.12` / `+3.98 pp`** |
| **SSVEP-BETA (`bench → beta`, 70 subj, In-Band `[8–80 Hz]`)** — `CNNFormer` / `SSVEPformer` | −3.86 / −4.58 pp | **`+7.55` / `+14.25 pp`** (`V4 +CLS`: **`+8.30` / `+14.82 pp`**) | **−1.00 / −0.25 pp** | **`+1.11` / `+8.39 pp`** |
| **MI (`BCIC-IV-2a`, 22-ch LOSO, 9 subj)** — `EEGNetRef` / `IFNet` | +10.29 / +5.96 pp *(clean −3.08 / −5.78 pp)* | **`+10.81` / `+7.34 pp`** (`P2 IFNet`: **`+8.06 pp`**) | **−0.85 / −1.58 pp** | **`+13.88` / `+12.23 pp`** |
| **Sleep (`Sleep-EDF-78 → MASS-SS3`, 1-ch, 5 folds)** — `AttnSleep` / `DeepSleepNet` | −7.41 / −9.93 pp *(clean −25.2 / −33.9 pp)* | **`+12.21` / `+17.82 pp`** | **−3.19 / −4.50 pp** | −2.20 / **`+11.77 pp`** |
| **Sleep (`MASS-SS3 → Sleep-EDF-78`, cross-montage, 5 folds)** — `AttnSleep` / `DeepSleepNet` | −16.10 / −21.46 pp *(clean −37.7 pp)* | **−1.01 / −2.34 pp** *(+15–19 pp over v1.0)* | −9.45 / −14.93 pp | −14.64 / −3.71 pp |

*Note on v1.0 cross-task checkpoints*: v1.0 DEAP Emotion neural results used domain-finetuned checkpoints (`use_finetuned=True`, `final12`), whereas v1.0 MI, Sleep, and SSVEP neural baselines evaluated zero-shot `EEGdenoiseNet` checkpoints (`use_finetuned=False`).

### 5. Phase-4 Cross-Task Removal Faithfulness (`AGE`/`CNL_band`), Corrected Black-Box `BAC` & Proxy-Failure Audit

To situate MTB-EEG directly against concurrent *TriX-EEG* (*arXiv:2611.21781*), we integrated Signal Validity (`DS`), Removal Faithfulness (`FS`, `AGE`, `CNL` + MTB-EEG complex-spectral **`CNL_band`**), Clean Norm Leakage, and model-agnostic black-box `BAC` into [`src/mtb_eeg/metrics/signal.py`](src/mtb_eeg/metrics/signal.py) and audited all **74 evaluation units** across MI (`9/9`), SSVEP (`35/35`), Sleep (`MASS-SS3 5/5 + Sleep-EDF-78 5/5`), and Emotion DEAP (`20/20`) (full tables in [`leaderboard/phase4_trix_audit_v1.md`](leaderboard/phase4_trix_audit_v1.md), [`proxy_vs_downstream_spearman_v1.csv`](leaderboard/proxy_vs_downstream_spearman_v1.csv), [`trix_rf_bac_profiles_v1.csv`](leaderboard/trix_rf_bac_profiles_v1.csv), [`sanity_checks_v1.csv`](leaderboard/sanity_checks_v1.csv), and [`fig7_trix_proxy_failure_and_cnl.pdf`](leaderboard/paper_assets/fig7_trix_proxy_failure_and_cnl.pdf)):

- **Where `TriX FS` Breaks vs. MTB-EEG `Task-Band CNL`**: While `TriX FS` replicates strong correlation in single-artifact MI (`ρ = +0.768` EOG, `+0.861` EMG), it **collapses across Sleep (`ρ = +0.167` MASS-SS3, `+0.024` Sleep-EDF-78), SSVEP (`+0.274` FBCCA, `+0.449` Deep), and Emotion Composite (`+0.418`)** because low `AGE` hides severe neural theft (`CNL = 0.608–0.645` in Sleep; `4f0` harmonic `CNL = 0.90` for `EEGDnet` in SSVEP). MTB-EEG's **`Task-Band CNL`** restores cross-task rank alignment to **`ρ = +0.929` (MASS-SS3), `+0.976` (Sleep-EDF-78), `+0.938` (SSVEP FBCCA), `+0.926` (SSVEP Deep), and `+0.632` (Emotion Composite)**—while still failing on `MI_Composite_P1` (`ρ = -0.288`), proving no signal proxy replaces true downstream decoding.
- **Mathematical & Empirical Fix to `TriX-EEG Eq. (31) BAC` Sign-Flip**: Evaluating frequency-band deletion sensitivity on the *reconstructed output* $f_\theta(\mathbf{y})$ instead of the *removed component* $\hat{\mathbf{a}} = \mathbf{y} - f_\theta(\mathbf{y})$ inverts ideal artifact removers (`Highpass4Hz` scores `0.124`, `3.6×` worse than `Identity = 0.449`, and untrained `DenoFlow` outscores trained `DenoFlow`). Computing `BAC` on $\hat{\mathbf{a}}$ fixes monotonicity (`Identity = 0.000`, `Highpass4Hz = 0.866`) and flips DEAP downstream rank correlation from **`ρ = -0.500 / -0.476 / -0.371` (`P1/P2/P3`)** to **`ρ = +0.976 / +0.952 / +1.000`** (MI EOG: `+0.109 → +0.654`).
- **Blind `DenoFlow` Removal Faithfulness**: Across MI, SSVEP, and Sleep, blind `DenoFlow-ComplexSpec` cuts `CNL` by **2.2×–3.3×** and Clean Norm Leakage by **2.2×–4.9×** relative to v1.0 oracle `EEGDnet` (MI `CNL 0.299 → 0.090`; SSVEP in-band `CNL 0.346 → 0.104`, `4f0` leakage `0.90 → 0.15`; Sleep `MASS-SS3` `CNL 0.608 → 0.278` with zero manual `α`).

### 6. Phase-5 Cross-Paradigm Showdown (`BandRouteNet` vs. `DenoFlow-MC`) & $2\times 2$ Factorial Regime Map

Porting *TriX-EEG*'s top-ranked architecture ([`src/mtb_eeg/denoiser/bandroutenet.py`](src/mtb_eeg/denoiser/bandroutenet.py), `BRAANetV2`, 0.21M params) and evaluating **332 zero-target-subject-leakage shards** (`213` head-to-head + `119` $2\times 2$ factorial `BandRouteNet+ComplexSpec` shards) at strict Core-3-SNR (`{-5, 0, +5} dB`) uncovers a **symmetric 2-vs-2 physiological regime split** ([`leaderboard/phase5_bandroutenet_vs_denoflow_v1.md`](leaderboard/phase5_bandroutenet_vs_denoflow_v1.md), [`phase5_paired_stats_v1.csv`](leaderboard/phase5_paired_stats_v1.csv), [`fig8_bandroutenet_vs_denoflow_regime_map.pdf`](leaderboard/paper_assets/fig8_bandroutenet_vs_denoflow_regime_map.pdf), and full IEEE Transactions manuscript in [`paper/`](paper/)):

| Zero-Target-Leakage Benchmark (Core-3-SNR `{-5, 0, +5} dB`, P1) | `BandRouteNet-TaskBlind` (1D, Time MSE) | `BandRouteNet+ComplexSpec` (1D Factorial) | `DenoFlow+ComplexSpec` (MC / 1D Flow) | Paired Diff & Latency (`BRN` vs. `DF`) |
|---|---:|---:|---:|---|
| **SSVEP `beta → bench` (9-ch, $N=35$, In-Band)** — `CNNFormer` / `SSVEPformer` | +0.36 / +1.05 pp | −4.93 / −0.54 pp | **`+14.27*` / `+9.85* pp`** | `DF` wins ($p = 2.9\times 10^{-10}$); **2.5 vs. 46.0 ms** (**18.4×** faster) |
| **SSVEP `bench → beta` (9-ch, $N=70$, In-Band)** — `CNNFormer` / `SSVEPformer` | +1.57 / +3.65 pp | −0.91 / +3.00 pp | **`+5.55*` / `+11.12* pp`** | `DF` wins ($p \le 9.6\times 10^{-9}$); **2.5 vs. 30.3 ms** (**12.1×** faster) |
| **MI `BCIC-IV-2a` LOSO (22-ch, $N=9$)** — `EEGNetRef` / `IFNet` | +8.25 / +3.63 pp *(Comp +8.72/+7.51)* | +8.11 / +2.89 pp *(Comp +8.49/+6.43)* | **`+10.81*` / `+7.34* pp`** *(Comp **`+13.88*`/`+12.23*`**)* | `DF` wins 9/9 subj ($p = 3.9\times 10^{-3}$); **12.8 vs. 80.7 ms** (**6.3×** faster) |
| **Sleep `EDF → MASS` (1-ch, $N=5$ folds, 0 α)** — `AttnSleep` / `DeepSleepNet` | **`+13.97` / `+20.13 pp`** | +9.85 / +18.07 pp | +12.21 / +17.82 pp | `BRN` wins (+1.76 / +2.31 pp); 22.2 vs. **8.5 ms** |
| **Sleep `MASS → EDF78` (1-ch cross-montage, $N=5$)** — `AttnSleep` / `DeepSleepNet` | **`+2.83` / `+8.37 pp`** *(Comp `DSNet` **+5.02**)* | — | −1.01 / −2.34 pp | `BRN` flips positive (+3.83 / +10.71 pp); 22.9 vs. **8.5 ms** |
| **Emotion `DEAP` 5-Fold (28-ch, $N=20$)** — All 4 Families (`TS` / `DC`) | **`+8.50* pp`** *(Comp **`+10.24*`**, Clean **+0.26**)* | — | +5.32 pp *(Comp +5.69)* | `BRN` wins ($p = 3.2\times 10^{-4}$); 699.6 vs. **56.7 ms** (`DF` **12.3×** faster) |

### 7. Phase-6 Deployment Robustness (`SafeGateDenoiser`), Realism Stress Suite v2 & Unified Montage-Agnostic `SpatialBandFlow` (v1.2)

To make MTB-EEG directly deployable under non-stationary real-world BCI/PSG streams and changing electrode montages, Phase 6 introduces three permanent library upgrades evaluated across **198 zero-target-subject-leakage shards** ([`leaderboard/phase6_robust_usable_v1.md`](leaderboard/phase6_robust_usable_v1.md), [`phase6_paired_stats_v1.csv`](leaderboard/phase6_paired_stats_v1.csv), and [`fig9_safegate_and_spatial_bandflow.pdf`](leaderboard/paper_assets/fig9_safegate_and_spatial_bandflow.pdf)):

1. **Realism Stress Suite v2 ([`src/mtb_eeg/stress_v2.py`](src/mtb_eeg/stress_v2.py))**: Evaluates non-stationary localized artifact bursts (`Burst-25%` duty cycle at `-5 dB`), per-trial single-electrode hardware impedance pops (`BadCh-Pop`, `8×` RMS), ultra-short `0.5 s` high-ITR SSVEP decoding, and continuous-stream expected utility (`Stream-Mix`: `50% Clean + 25% Mild +5 dB + 25% Severe -5 dB Composite`; `70/15/15` for overnight PSG).
2. **Plug-and-Play `SafeGateDenoiser` Wrapper ([`src/mtb_eeg/denoiser/safegate.py`](src/mtb_eeg/denoiser/safegate.py))**: Wraps *any* `BaseDenoiser` with per-trial MAD bad-channel isolation, smooth sub-window adaptive trust gating, and a zero-calibration **Neural-Theft Veto**:
   - **Zero-Calibration Sleep Slow-Wave Rescue**: Without a single calibration epoch (`X_cal = None`), `SafeGate` rescues `BandRouteNet_EEGDN_Oracle` clean collapse by **`+29.75 pp`** on `MASS-SS3` (`-48.44 → -18.68 pp`) and **`+17.27 pp`** on `Sleep-EDF-78`, while flipping cross-montage `DenoFlow_1D` (`MASS → EDF78`) Core-3 gain from **`-3.08 pp` to `+5.07 pp`** (`5/5` folds).
   - **Hardware Sensor-Fault Shielding**: Under a single popping electrode (`BadCh-Pop`), multi-channel `DenoFlow_MC` broadcasts the fault across channels (`+2.90 pp` on SSVEP Bench, `+1.13 pp` on SSVEP BETA, `+8.01 pp` on MI); `+SafeGate` elevates recovery to **`+43.64 pp`** (`35/35` win, $p < 10^{-6}$), **`+29.80 pp`** (`69/70` win, $p < 10^{-6}$), and **`+25.68 pp`** (`9/9` win, $p = 3.9\times 10^{-3}$).
3. **Unified Montage-Agnostic `SpatialBandFlowDenoiser` ([`src/mtb_eeg/denoiser/spatial_bandflow.py`](src/mtb_eeg/denoiser/spatial_bandflow.py), `0.56M` params)**: Combines 6-band FFT spectral routing, parallel dilated depthwise-separable TCNs, and permutation-equivariant `Any-C` Axial Self-Attention inside Rectified Flow:
   - **Bridges the 2-vs-2 Regime Split**: Achieves **#1 Core-3 & Composite gains simultaneously** on 22-ch `MI BCIC-IV-2a` (**`+9.91 / +14.02 pp`**, beating both `DenoFlow_MC` `+9.07/+13.05` and `BandRouteNet` `+5.94/+8.11`, $p = 0.027$; `+SafeGate` reaches **`+26.35 pp`** `BadCh-Pop`) **and** on 28-ch `Emotion DEAP` (**`+8.96 / +10.64 pp`** on `P1` and **`+5.18 / +5.19 pp`** on `P2`, beating `DenoFlow_MC` $p = 3.6\times 10^{-5}$ and `BandRouteNet` `+8.50/+10.24` at **2.7× lower latency**, `208.7 vs. 566.6 ms`).
   - **True Zero-Shot Cross-Hardware Transfer (`22-ch BCIC-IV-2a → 20-ch OpenBMI`, $N=54$ Subjects)**: While fixed-montage `DenoFlow_MC` cannot execute across differing channel counts, zero-shot `SpatialBandFlow_ZeroShot_BCIC2a` (`15.5 ms`, **3.4× faster** than `BandRouteNet`) outperforms `BandRouteNet_ZeroShot` (`43/54` subjects, $p = 2.1\times 10^{-5}$), `ASR` (`48/54`, $p = 1.0\times 10^{-6}$), and `EEGDnet_Oracle` (`41/54`, $p = 8.0\times 10^{-6}$), retaining **84%** of full 5-fold within-hardware `OpenBMI` training (`+2.66 vs. +3.17 pp`, `+SafeGate` `BadCh-Pop +9.68 pp`).

---

## Quickstart (Zero Data Download, Runs on CPU in Seconds)

```bash
pip install -e .
mtb-eeg quickstart --output runs/quickstart
```

## Standalone Weights & HuggingFace Hub Bundles

**TED-Bench** bundles its self-contained neural runtime under `src/mtb_eeg/_runtime/` (no dependency on legacy experiment directories). Point `MTB_EEG_WEIGHTS_ROOT` to a downloaded HuggingFace Hub bundle (or export sharded <50 GiB release bundles via `scripts/hub/export_hub_bundle.py`):

```bash
# Export SHA-256 verified Hub release bundles (baselines 3.2 GiB, decoders_core 3.4 GiB)
python scripts/hub/export_hub_bundle.py --out-dir hub_release_v1 --only baselines decoders_core

# Run standalone neural + classical inference using only the Hub weights directory
export MTB_EEG_WEIGHTS_ROOT=/path/to/hub_release_v1/baselines
python -m unittest tests.test_standalone -v
```

## Evaluate Your Own EEG Denoising Model

Subclass `BaseDenoiser` and call `evaluate()` — zero decoder retraining required in **Quick Track (P1 + P2)**:

```python
from mtb_eeg import (
    BaseDenoiser,
    SafeGateDenoiser,
    SpatialBandFlowDenoiser,
    SpatialBandFlowModel,
    evaluate,
)

# 1) Wrap ANY existing denoiser with hardware bad-channel isolation & adaptive trust gating
safe_denoiser = SafeGateDenoiser(my_denoiser)  # optional: .fit_calibration(X_cal, sfreq=256.0)

# 2) Or instantiate the unified montage-agnostic Any-C SpatialBandFlowDenoiser (runs on C=1..128)
sbf = SpatialBandFlowDenoiser(SpatialBandFlowModel(sfreq=256.0, steps=4), device="cuda")
```

Or subclass `BaseDenoiser` directly — zero decoder retraining required in **Quick Track (P1 + P2)**:

```python
from mtb_eeg import BaseDenoiser, IdentityDenoiser, WaveletBayesDenoiser, evaluate

class MyDenoiser(BaseDenoiser):
    name = "MyModel"
    mode = "blind"              # or "oracle_artifact"
    spatial = "single_channel"  # or "multi_channel"

    def denoise(self, x, sfreq, artifact_type=None, channel_names=None, task=None):
        # x: np.ndarray [N, C, T] -> return denoised array of identical shape
        return my_forward(x, sfreq)
```

See [`examples/evaluate_custom_denoiser.py`](examples/evaluate_custom_denoiser.py) for a runnable end-to-end example.

## License

Apache License 2.0.
