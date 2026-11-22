# MTB-EEG v1.0 Full-Curve Leaderboard (-7..+2 dB, 10 SNRs)

# MTB-EEG Stratified Evaluation Leaderboard

## EMOTION / DEAP (subject_dependent_trial_cv) — DeepConvNet [A] | denoiser_aware | locked_development_alpha (n=20)
Clean baseline: **51.79%** | Raw noisy: **47.71%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 50.23 | +2.52 | +0.51 | 30.00 | 0.0604 |
| 2 | CT_DCENet | 49.91 | +2.03 | +0.04 | 35.00 | 0.4216 |
| 3 | SimpleCNN | 49.47 | +2.40 | -0.02 | 25.00 | 0.0119* |
| 4 | EEGIFNet | 48.37 | +0.73 | -0.50 | 50.00 | 0.4610 |
| 5 | EEGDnet | 47.73 | +0.76 | +1.37 | 35.00 | 0.4216 |
| 6 | WaveletBayes | 45.87 | -0.27 | +1.87 | 70.00 | 0.4610 |

## EMOTION / DEAP (subject_dependent_trial_cv) — DeepConvNet [A] | frozen_clean | locked_development_alpha (n=20)
Clean baseline: **55.48%** | Raw noisy: **47.74%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 53.08 | +5.34 | -0.50 | 10.00 | 0.0003*** |
| 2 | CT_DCENet | 52.88 | +5.14 | -0.79 | 10.00 | 0.0003*** |
| 3 | SimpleCNN | 52.14 | +4.39 | -1.42 | 15.00 | 0.0004*** |
| 4 | BandpassNotch | 51.16 | +3.42 | -0.39 | 15.00 | 0.0005*** |
| 5 | EEGIFNet | 51.11 | +3.37 | -1.16 | 15.00 | 0.0013** |
| 6 | ASR | 48.03 | +0.28 | -5.13 | 40.00 | 1.0000 |
| 7 | Identity | 47.74 | +0.00 | +0.00 | 0.00 | -- |
| 8 | EEGDnet | 47.74 | -0.00 | -4.51 | 35.00 | 1.0000 |
| 9 | WaveletBayes | 46.34 | -1.40 | -4.67 | 70.00 | 0.1595 |

## EMOTION / DEAP (subject_dependent_trial_cv) — DeepConvNet [A] | noise_augmented | locked_development_alpha (n=20)
Clean baseline: **51.19%** | Raw noisy: **46.89%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CT_DCENet | 51.04 | +4.15 | +0.09 | 15.00 | 0.0023** |
| 2 | ResCNN | 50.82 | +3.93 | +0.22 | 15.00 | 0.0029** |
| 3 | SimpleCNN | 50.27 | +3.38 | -0.27 | 10.00 | 0.0029** |
| 4 | EEGIFNet | 49.95 | +3.07 | +0.20 | 20.00 | 0.0017** |
| 5 | BandpassNotch | 49.38 | +2.49 | +0.19 | 15.00 | 0.0029** |
| 6 | ASR | 48.23 | +1.34 | -2.94 | 45.00 | 0.6073 |
| 7 | EEGDnet | 47.37 | +0.48 | -2.32 | 40.00 | 0.6073 |
| 8 | Identity | 46.89 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 46.53 | -0.36 | -2.26 | 65.00 | 0.6073 |

## EMOTION / DEAP (subject_dependent_trial_cv) — DeepConvNet [V] | denoiser_aware | locked_development_alpha (n=20)
Clean baseline: **56.03%** | Raw noisy: **50.09%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CT_DCENet | 53.77 | +3.68 | +0.11 | 15.00 | 0.0004*** |
| 2 | ResCNN | 53.54 | +4.10 | -0.40 | 5.00 | 0.0000*** |
| 3 | SimpleCNN | 52.95 | +4.07 | -1.42 | 10.00 | 0.0004*** |
| 4 | EEGIFNet | 52.66 | +2.13 | +0.39 | 15.00 | 0.0385* |
| 5 | EEGDnet | 49.31 | +1.74 | +2.42 | 25.00 | 0.0362* |
| 6 | WaveletBayes | 47.73 | -0.25 | +3.38 | 55.00 | 0.7562 |

## EMOTION / DEAP (subject_dependent_trial_cv) — DeepConvNet [V] | frozen_clean | locked_development_alpha (n=20)
Clean baseline: **58.56%** | Raw noisy: **49.16%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 55.50 | +6.34 | +0.23 | 10.00 | 0.0001*** |
| 2 | CT_DCENet | 54.93 | +5.77 | -0.48 | 10.00 | 0.0001*** |
| 3 | SimpleCNN | 54.12 | +4.96 | -0.68 | 10.00 | 0.0003*** |
| 4 | EEGIFNet | 53.36 | +4.20 | -0.03 | 15.00 | 0.0004*** |
| 5 | BandpassNotch | 53.32 | +4.16 | +1.19 | 10.00 | 0.0003*** |
| 6 | Identity | 49.16 | +0.00 | +0.00 | 0.00 | -- |
| 7 | EEGDnet | 47.14 | -2.02 | -4.69 | 50.00 | 0.5222 |
| 8 | ASR | 46.33 | -2.83 | -11.24 | 55.00 | 0.5222 |
| 9 | WaveletBayes | 46.11 | -3.05 | -3.98 | 85.00 | 0.0070** |

## EMOTION / DEAP (subject_dependent_trial_cv) — DeepConvNet [V] | noise_augmented | locked_development_alpha (n=20)
Clean baseline: **54.45%** | Raw noisy: **48.44%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CT_DCENet | 53.50 | +5.06 | -0.54 | 20.00 | 0.0051** |
| 2 | ResCNN | 53.38 | +4.94 | -0.32 | 20.00 | 0.0035** |
| 3 | SimpleCNN | 52.81 | +4.37 | -0.80 | 20.00 | 0.0028** |
| 4 | EEGIFNet | 52.47 | +4.04 | -0.53 | 20.00 | 0.0017** |
| 5 | BandpassNotch | 51.97 | +3.53 | -0.33 | 25.00 | 0.0051** |
| 6 | EEGDnet | 48.86 | +0.43 | -6.03 | 40.00 | 0.4610 |
| 7 | Identity | 48.44 | +0.00 | +0.00 | 0.00 | -- |
| 8 | WaveletBayes | 47.15 | -1.29 | -2.07 | 80.00 | 0.0095** |
| 9 | ASR | 47.12 | -1.32 | -8.23 | 70.00 | 0.4610 |

## EMOTION / DEAP (subject_dependent_trial_cv) — TSception [A] | denoiser_aware | locked_development_alpha (n=20)
Clean baseline: **53.79%** | Raw noisy: **47.84%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CT_DCENet | 51.15 | +3.30 | -1.38 | 20.00 | 0.0256* |
| 2 | ResCNN | 50.95 | +4.61 | +0.15 | 15.00 | 0.0101* |
| 3 | SimpleCNN | 50.13 | +3.24 | -0.15 | 30.00 | 0.0116* |
| 4 | EEGIFNet | 48.78 | +1.76 | +0.35 | 45.00 | 0.3693 |
| 5 | EEGDnet | 48.16 | +0.40 | +1.43 | 40.00 | 0.5885 |
| 6 | WaveletBayes | 47.57 | -0.13 | +1.34 | 50.00 | 0.7841 |

## EMOTION / DEAP (subject_dependent_trial_cv) — TSception [A] | frozen_clean | locked_development_alpha (n=20)
Clean baseline: **55.16%** | Raw noisy: **43.92%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 51.46 | +7.53 | -0.10 | 5.00 | 0.0001*** |
| 2 | CT_DCENet | 50.75 | +6.82 | -1.38 | 5.00 | 0.0000*** |
| 3 | EEGIFNet | 49.79 | +5.87 | -0.69 | 15.00 | 0.0003*** |
| 4 | SimpleCNN | 49.67 | +5.74 | -0.75 | 5.00 | 0.0001*** |
| 5 | BandpassNotch | 48.51 | +4.59 | -0.69 | 15.00 | 0.0003*** |
| 6 | ASR | 44.96 | +1.04 | -8.68 | 35.00 | 0.4749 |
| 7 | EEGDnet | 44.78 | +0.86 | -3.75 | 30.00 | 0.3693 |
| 8 | Identity | 43.92 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 43.37 | -0.55 | -2.32 | 55.00 | 0.3693 |

## EMOTION / DEAP (subject_dependent_trial_cv) — TSception [A] | noise_augmented | locked_development_alpha (n=20)
Clean baseline: **52.06%** | Raw noisy: **47.72%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | SimpleCNN | 51.36 | +3.64 | -0.15 | 15.00 | 0.0039** |
| 2 | CT_DCENet | 51.31 | +3.59 | -0.12 | 20.00 | 0.0139* |
| 3 | ResCNN | 51.17 | +3.45 | -0.13 | 25.00 | 0.0139* |
| 4 | EEGIFNet | 50.81 | +3.09 | -0.49 | 25.00 | 0.0139* |
| 5 | BandpassNotch | 50.36 | +2.64 | +0.01 | 20.00 | 0.0139* |
| 6 | EEGDnet | 48.89 | +1.17 | -1.36 | 30.00 | 0.2691 |
| 7 | Identity | 47.72 | +0.00 | +0.00 | 0.00 | -- |
| 8 | WaveletBayes | 47.52 | -0.20 | -0.36 | 55.00 | 0.5459 |
| 9 | ASR | 47.07 | -0.65 | -5.26 | 55.00 | 0.4610 |

## EMOTION / DEAP (subject_dependent_trial_cv) — TSception [V] | denoiser_aware | locked_development_alpha (n=20)
Clean baseline: **58.61%** | Raw noisy: **47.89%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 54.64 | +6.75 | +0.62 | 10.00 | 0.0001*** |
| 2 | CT_DCENet | 54.03 | +5.92 | -0.46 | 5.00 | 0.0001*** |
| 3 | SimpleCNN | 52.51 | +5.10 | -0.68 | 15.00 | 0.0004*** |
| 4 | EEGIFNet | 51.24 | +3.87 | +0.16 | 20.00 | 0.0020** |
| 5 | EEGDnet | 49.51 | +2.60 | +2.96 | 15.00 | 0.0003*** |
| 6 | WaveletBayes | 47.22 | -0.11 | +1.59 | 55.00 | 0.8983 |

## EMOTION / DEAP (subject_dependent_trial_cv) — TSception [V] | frozen_clean | locked_development_alpha (n=20)
Clean baseline: **61.98%** | Raw noisy: **45.67%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 55.86 | +10.20 | -0.45 | 5.00 | 0.0001*** |
| 2 | CT_DCENet | 53.96 | +8.29 | -2.51 | 10.00 | 0.0003*** |
| 3 | EEGIFNet | 53.70 | +8.03 | -2.04 | 10.00 | 0.0001*** |
| 4 | SimpleCNN | 53.26 | +7.60 | -2.63 | 5.00 | 0.0001*** |
| 5 | BandpassNotch | 52.52 | +6.86 | -0.29 | 5.00 | 0.0001*** |
| 6 | EEGDnet | 47.53 | +1.86 | -7.07 | 25.00 | 0.0192* |
| 7 | ASR | 45.98 | +0.31 | -14.38 | 50.00 | 0.8983 |
| 8 | Identity | 45.67 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 44.92 | -0.75 | -7.12 | 70.00 | 0.0430* |

## EMOTION / DEAP (subject_dependent_trial_cv) — TSception [V] | noise_augmented | locked_development_alpha (n=20)
Clean baseline: **56.81%** | Raw noisy: **47.86%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 54.51 | +6.66 | -0.16 | 5.00 | 0.0001*** |
| 2 | SimpleCNN | 53.72 | +5.86 | -0.76 | 10.00 | 0.0001*** |
| 3 | EEGIFNet | 53.47 | +5.61 | -0.22 | 10.00 | 0.0001*** |
| 4 | BandpassNotch | 53.14 | +5.28 | -1.13 | 10.00 | 0.0001*** |
| 5 | CT_DCENet | 52.83 | +4.98 | -0.71 | 20.00 | 0.0013** |
| 6 | EEGDnet | 49.92 | +2.07 | -4.08 | 15.00 | 0.0081** |
| 7 | Identity | 47.86 | +0.00 | +0.00 | 0.00 | -- |
| 8 | ASR | 47.47 | -0.39 | -8.43 | 50.00 | 0.8124 |
| 9 | WaveletBayes | 47.21 | -0.65 | -4.41 | 65.00 | 0.4323 |

## MI / mi_bci (cross_session) — EEGNetRef [MI] | denoiser_aware | native (n=9)
Clean baseline: **46.33%** | Raw noisy: **31.31%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 41.35 | +10.03 | -2.10 | 0.00 | 0.0195* |
| 2 | EEGIFNet | 41.06 | +10.90 | -2.32 | 22.22 | 0.0820 |
| 3 | ResCNN | 39.39 | +9.64 | -4.63 | 11.11 | 0.0820 |
| 4 | SimpleCNN | 37.27 | +8.32 | -2.51 | 33.33 | 0.0820 |
| 5 | CT_DCENet | 36.69 | +7.59 | -3.99 | 0.00 | 0.0195* |

## MI / mi_bci (cross_session) — EEGNetRef [MI] | frozen_clean | native (n=9)
Clean baseline: **49.27%** | Raw noisy: **27.61%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CT_DCENet | 38.40 | +10.79 | -8.98 | 11.11 | 0.0469* |
| 2 | SimpleCNN | 38.23 | +10.62 | -6.86 | 11.11 | 0.0469* |
| 3 | EEGDnet | 38.16 | +10.55 | -3.08 | 11.11 | 0.0469* |
| 4 | ResCNN | 38.15 | +10.53 | -6.70 | 11.11 | 0.0469* |
| 5 | EEGIFNet | 37.92 | +10.31 | -5.64 | 22.22 | 0.0469* |
| 6 | ASR | 34.85 | +7.24 | -0.00 | 0.00 | 0.0312* |
| 7 | BandpassNotch | 32.50 | +4.89 | -1.31 | 11.11 | 0.0469* |
| 8 | WaveletBayes | 27.95 | +0.34 | -0.50 | 0.00 | 0.0312* |
| 9 | Identity | 27.61 | +0.00 | +0.00 | 0.00 | -- |

## MI / mi_bci (cross_session) — EEGNetRef [MI] | noise_augmented | native (n=9)
Clean baseline: **41.74%** | Raw noisy: **36.37%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ASR | 39.26 | +2.89 | +0.15 | 11.11 | 0.0625 |
| 2 | EEGDnet | 38.23 | +1.86 | -2.65 | 44.44 | 1.0000 |
| 3 | BandpassNotch | 38.20 | +1.83 | -0.19 | 44.44 | 1.0000 |
| 4 | EEGIFNet | 37.79 | +1.42 | -2.89 | 66.67 | 1.0000 |
| 5 | SimpleCNN | 37.11 | +0.74 | -4.18 | 55.56 | 1.0000 |
| 6 | ResCNN | 36.69 | +0.32 | -4.07 | 55.56 | 1.0000 |
| 7 | Identity | 36.37 | +0.00 | +0.00 | 0.00 | -- |
| 8 | WaveletBayes | 36.35 | -0.02 | -0.35 | 55.56 | 1.0000 |
| 9 | CT_DCENet | 36.16 | -0.20 | -6.44 | 55.56 | 1.0000 |

## MI / mi_bci (cross_session) — IFNet [MI] | denoiser_aware | native (n=9)
Clean baseline: **71.60%** | Raw noisy: **49.96%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 58.55 | +8.59 | -2.75 | 0.00 | 0.0195* |
| 2 | EEGIFNet | 58.39 | +8.95 | -2.59 | 0.00 | 0.0195* |
| 3 | ResCNN | 58.14 | +8.48 | -4.21 | 0.00 | 0.0195* |
| 4 | SimpleCNN | 57.28 | +7.59 | -4.61 | 0.00 | 0.0195* |
| 5 | CT_DCENet | 54.76 | +5.87 | -6.00 | 11.11 | 0.0195* |

## MI / mi_bci (cross_session) — IFNet [MI] | frozen_clean | native (n=9)
Clean baseline: **76.70%** | Raw noisy: **46.33%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ASR | 58.14 | +11.82 | +0.15 | 0.00 | 0.0312* |
| 2 | EEGDnet | 53.66 | +7.33 | -5.78 | 0.00 | 0.0312* |
| 3 | EEGIFNet | 53.38 | +7.05 | -6.16 | 11.11 | 0.0469* |
| 4 | ResCNN | 52.96 | +6.64 | -4.76 | 11.11 | 0.0469* |
| 5 | SimpleCNN | 52.17 | +5.84 | -6.24 | 11.11 | 0.0469* |
| 6 | CT_DCENet | 50.26 | +3.94 | -10.65 | 11.11 | 0.0781 |
| 7 | BandpassNotch | 47.08 | +0.75 | -0.35 | 11.11 | 0.0586 |
| 8 | Identity | 46.33 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 46.13 | -0.20 | -0.93 | 66.67 | 0.4258 |

## MI / mi_bci (cross_session) — IFNet [MI] | noise_augmented | native (n=9)
Clean baseline: **70.56%** | Raw noisy: **56.39%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ASR | 64.39 | +8.01 | +0.19 | 0.00 | 0.0312* |
| 2 | EEGDnet | 61.02 | +4.64 | -3.05 | 0.00 | 0.0312* |
| 3 | ResCNN | 60.21 | +3.82 | -3.67 | 22.22 | 0.2969 |
| 4 | SimpleCNN | 60.04 | +3.65 | -4.21 | 22.22 | 0.1953 |
| 5 | EEGIFNet | 59.83 | +3.45 | -5.10 | 22.22 | 0.2969 |
| 6 | BandpassNotch | 57.69 | +1.30 | +0.00 | 0.00 | 0.0312* |
| 7 | CT_DCENet | 57.26 | +0.87 | -6.66 | 44.44 | 0.8516 |
| 8 | Identity | 56.39 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 56.09 | -0.30 | +0.42 | 55.56 | 0.8516 |

## MI / mi_bci (zero_cal) — EEGNetRef [MI] | denoiser_aware | native (n=9)
Clean baseline: **42.57%** | Raw noisy: **31.34%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 39.14 | +7.80 | -0.67 | 0.00 | 0.0195* |
| 2 | ResCNN | 39.05 | +7.26 | -1.69 | 33.33 | 0.0586 |
| 3 | EEGIFNet | 38.61 | +7.13 | -1.25 | 11.11 | 0.0586 |
| 4 | CT_DCENet | 38.21 | +6.11 | -2.19 | 22.22 | 0.0586 |
| 5 | SimpleCNN | 37.72 | +6.94 | -1.38 | 11.11 | 0.0469* |

## MI / mi_bci (zero_cal) — EEGNetRef [MI] | frozen_clean | native (n=9)
Clean baseline: **44.87%** | Raw noisy: **27.65%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | SimpleCNN | 34.29 | +6.64 | -5.06 | 0.00 | 0.0312* |
| 2 | CT_DCENet | 33.96 | +6.31 | -6.27 | 0.00 | 0.0312* |
| 3 | ResCNN | 33.95 | +6.31 | -6.01 | 0.00 | 0.0312* |
| 4 | EEGDnet | 33.52 | +5.87 | -5.57 | 0.00 | 0.0312* |
| 5 | EEGIFNet | 32.58 | +4.93 | -8.23 | 0.00 | 0.0312* |
| 6 | ASR | 30.79 | +3.15 | -0.04 | 11.11 | 0.0312* |
| 7 | BandpassNotch | 30.67 | +3.03 | -1.39 | 0.00 | 0.0312* |
| 8 | Identity | 27.65 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 27.64 | -0.00 | +0.02 | 55.56 | 0.8203 |

## MI / mi_bci (zero_cal) — EEGNetRef [MI] | noise_augmented | native (n=9)
Clean baseline: **39.70%** | Raw noisy: **36.53%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 37.31 | +0.78 | -1.53 | 33.33 | 1.0000 |
| 2 | ResCNN | 37.03 | +0.50 | -1.65 | 55.56 | 1.0000 |
| 3 | EEGIFNet | 37.01 | +0.47 | -1.94 | 33.33 | 1.0000 |
| 4 | ASR | 36.98 | +0.44 | -0.50 | 22.22 | 1.0000 |
| 5 | SimpleCNN | 36.96 | +0.42 | -1.78 | 44.44 | 1.0000 |
| 6 | BandpassNotch | 36.85 | +0.32 | -0.68 | 66.67 | 1.0000 |
| 7 | CT_DCENet | 36.67 | +0.13 | -1.85 | 44.44 | 1.0000 |
| 8 | Identity | 36.53 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 36.39 | -0.15 | +0.06 | 66.67 | 1.0000 |

## MI / mi_bci (zero_cal) — IFNet [MI] | denoiser_aware | native (n=9)
Clean baseline: **43.83%** | Raw noisy: **38.07%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 41.92 | +3.85 | +0.16 | 22.22 | 0.0312* |
| 2 | SimpleCNN | 41.65 | +4.06 | -0.07 | 11.11 | 0.0312* |
| 3 | EEGDnet | 41.62 | +4.01 | -0.37 | 11.11 | 0.0312* |
| 4 | EEGIFNet | 41.12 | +3.48 | -1.46 | 11.11 | 0.0312* |
| 5 | CT_DCENet | 39.79 | +3.06 | -2.56 | 0.00 | 0.0195* |

## MI / mi_bci (zero_cal) — IFNet [MI] | frozen_clean | native (n=9)
Clean baseline: **45.87%** | Raw noisy: **33.43%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 37.96 | +4.54 | -2.91 | 0.00 | 0.0312* |
| 2 | EEGIFNet | 37.67 | +4.24 | -3.61 | 11.11 | 0.0312* |
| 3 | ASR | 37.54 | +4.11 | -0.33 | 0.00 | 0.0312* |
| 4 | SimpleCNN | 37.35 | +3.93 | -3.68 | 0.00 | 0.0312* |
| 5 | ResCNN | 37.25 | +3.82 | -3.29 | 0.00 | 0.0312* |
| 6 | CT_DCENet | 36.20 | +2.77 | -5.38 | 11.11 | 0.1172 |
| 7 | BandpassNotch | 33.96 | +0.53 | +0.15 | 22.22 | 0.1172 |
| 8 | WaveletBayes | 33.49 | +0.07 | -0.71 | 55.56 | 0.8203 |
| 9 | Identity | 33.43 | +0.00 | +0.00 | 0.00 | -- |

## MI / mi_bci (zero_cal) — IFNet [MI] | noise_augmented | native (n=9)
Clean baseline: **43.60%** | Raw noisy: **40.91%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 40.91 | +0.00 | +0.00 | 0.00 | -- |
| 2 | ASR | 40.88 | -0.04 | -0.69 | 55.56 | 1.0000 |
| 3 | BandpassNotch | 40.62 | -0.29 | -0.58 | 55.56 | 1.0000 |
| 4 | WaveletBayes | 40.15 | -0.76 | -1.18 | 100.00 | 0.0312* |
| 5 | EEGDnet | 39.12 | -1.79 | -3.45 | 77.78 | 0.9023 |
| 6 | EEGIFNet | 38.71 | -2.20 | -3.81 | 77.78 | 0.8203 |
| 7 | ResCNN | 38.64 | -2.28 | -3.69 | 66.67 | 0.8203 |
| 8 | SimpleCNN | 37.97 | -2.94 | -4.46 | 77.78 | 0.3281 |
| 9 | CT_DCENet | 37.47 | -3.44 | -5.52 | 77.78 | 0.1367 |

## MI / openbmi_mi (cross_session) — EEGNetRef [MI] | denoiser_aware | native (n=54)
Clean baseline: **55.97%** | Raw noisy: **53.01%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 55.12 | +2.11 | -0.09 | 40.74 | 0.3563 |
| 2 | ResCNN | 54.99 | +2.01 | -1.25 | 44.44 | 0.3563 |
| 3 | EEGIFNet | 54.36 | +1.78 | -1.17 | 42.59 | 0.3563 |
| 4 | SimpleCNN | 53.96 | +1.44 | -0.63 | 42.59 | 0.3563 |
| 5 | CT_DCENet | 53.43 | +1.16 | -1.63 | 46.30 | 0.3563 |

## MI / openbmi_mi (cross_session) — EEGNetRef [MI] | frozen_clean | native (n=54)
Clean baseline: **56.82%** | Raw noisy: **52.99%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 55.36 | +2.37 | -0.46 | 35.19 | 0.0438* |
| 2 | EEGIFNet | 55.28 | +2.29 | -0.92 | 40.74 | 0.0944 |
| 3 | ResCNN | 54.99 | +2.00 | -1.14 | 38.89 | 0.1039 |
| 4 | SimpleCNN | 54.91 | +1.93 | -1.31 | 38.89 | 0.1039 |
| 5 | CT_DCENet | 54.59 | +1.60 | -1.84 | 40.74 | 0.1295 |
| 6 | BandpassNotch | 54.41 | +1.43 | -0.19 | 42.59 | 0.1039 |
| 7 | ASR | 54.40 | +1.41 | +0.17 | 29.63 | 0.0068** |
| 8 | Identity | 52.99 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 52.96 | -0.03 | -0.15 | 37.04 | 0.5073 |

## MI / openbmi_mi (cross_session) — EEGNetRef [MI] | noise_augmented | native (n=54)
Clean baseline: **54.39%** | Raw noisy: **52.55%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | SimpleCNN | 53.21 | +0.66 | -1.27 | 42.59 | 0.8805 |
| 2 | EEGDnet | 53.10 | +0.55 | -1.47 | 57.41 | 1.0000 |
| 3 | EEGIFNet | 53.04 | +0.49 | -1.38 | 46.30 | 1.0000 |
| 4 | BandpassNotch | 53.03 | +0.48 | -0.69 | 40.74 | 0.8805 |
| 5 | ResCNN | 53.02 | +0.47 | -1.45 | 42.59 | 1.0000 |
| 6 | ASR | 52.56 | +0.02 | -0.42 | 40.74 | 1.0000 |
| 7 | Identity | 52.55 | +0.00 | +0.00 | 0.00 | -- |
| 8 | CT_DCENet | 52.54 | -0.00 | -2.06 | 48.15 | 1.0000 |
| 9 | WaveletBayes | 52.46 | -0.09 | -0.15 | 51.85 | 1.0000 |

## MI / openbmi_mi (cross_session) — IFNet [MI] | denoiser_aware | native (n=54)
Clean baseline: **68.99%** | Raw noisy: **63.42%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 66.64 | +3.22 | +0.44 | 12.96 | 0.0000*** |
| 2 | EEGIFNet | 66.50 | +2.88 | -0.31 | 18.52 | 0.0000*** |
| 3 | SimpleCNN | 66.22 | +2.27 | -0.46 | 25.93 | 0.0001*** |
| 4 | ResCNN | 66.16 | +2.36 | -0.58 | 16.67 | 0.0000*** |
| 5 | CT_DCENet | 64.68 | +1.46 | -1.60 | 31.48 | 0.0048** |

## MI / openbmi_mi (cross_session) — IFNet [MI] | frozen_clean | native (n=54)
Clean baseline: **71.01%** | Raw noisy: **65.02%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 67.74 | +2.72 | +0.22 | 18.52 | 0.0000*** |
| 2 | EEGIFNet | 67.58 | +2.56 | -0.73 | 27.78 | 0.0000*** |
| 3 | ResCNN | 67.29 | +2.27 | -0.58 | 24.07 | 0.0000*** |
| 4 | SimpleCNN | 67.11 | +2.09 | -0.60 | 24.07 | 0.0001*** |
| 5 | ASR | 66.31 | +1.29 | -0.11 | 33.33 | 0.0059** |
| 6 | CT_DCENet | 65.96 | +0.94 | -1.76 | 42.59 | 0.0550 |
| 7 | BandpassNotch | 65.45 | +0.43 | +0.19 | 16.67 | 0.0000*** |
| 8 | Identity | 65.02 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 64.91 | -0.11 | +0.36 | 59.26 | 0.2896 |

## MI / openbmi_mi (cross_session) — IFNet [MI] | noise_augmented | native (n=54)
Clean baseline: **69.62%** | Raw noisy: **65.21%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 66.88 | +1.67 | -0.38 | 22.22 | 0.0008*** |
| 2 | EEGIFNet | 66.47 | +1.26 | -1.06 | 31.48 | 0.0154* |
| 3 | ResCNN | 66.35 | +1.14 | -1.14 | 29.63 | 0.0166* |
| 4 | ASR | 66.25 | +1.04 | +0.07 | 35.19 | 0.0253* |
| 5 | SimpleCNN | 66.25 | +1.03 | -1.10 | 35.19 | 0.0253* |
| 6 | BandpassNotch | 65.37 | +0.15 | +0.11 | 42.59 | 0.4729 |
| 7 | Identity | 65.21 | +0.00 | +0.00 | 0.00 | -- |
| 8 | CT_DCENet | 65.16 | -0.05 | -2.22 | 46.30 | 0.8464 |
| 9 | WaveletBayes | 64.93 | -0.28 | +0.11 | 66.67 | 0.0253* |

## MI / openbmi_mi (zero_cal) — EEGNetRef [MI] | denoiser_aware | native (n=5)
Clean baseline: **69.50%** | Raw noisy: **60.04%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 65.79 | +5.75 | -0.80 | 0.00 | -- |
| 2 | SimpleCNN | 65.42 | +4.97 | -1.24 | 0.00 | -- |
| 3 | EEGDnet | 65.31 | +4.70 | -0.40 | 0.00 | -- |
| 4 | EEGIFNet | 65.23 | +5.01 | -1.36 | 0.00 | -- |
| 5 | CT_DCENet | 64.40 | +4.86 | -2.35 | 0.00 | -- |

## MI / openbmi_mi (zero_cal) — EEGNetRef [MI] | frozen_clean | native (n=5)
Clean baseline: **71.73%** | Raw noisy: **56.54%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 64.12 | +7.58 | -4.12 | 0.00 | -- |
| 2 | SimpleCNN | 63.79 | +7.25 | -4.67 | 0.00 | -- |
| 3 | EEGDnet | 63.63 | +7.09 | -4.05 | 0.00 | -- |
| 4 | CT_DCENet | 62.73 | +6.19 | -5.27 | 0.00 | -- |
| 5 | BandpassNotch | 62.30 | +5.76 | -2.55 | 0.00 | -- |
| 6 | EEGIFNet | 61.97 | +5.43 | -5.75 | 0.00 | -- |
| 7 | ASR | 58.90 | +2.36 | -0.30 | 0.00 | -- |
| 8 | Identity | 56.54 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 56.28 | -0.26 | +0.07 | 100.00 | -- |

## MI / openbmi_mi (zero_cal) — EEGNetRef [MI] | noise_augmented | native (n=5)
Clean baseline: **68.20%** | Raw noisy: **64.52%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 65.03 | +0.51 | -0.35 | 40.00 | -- |
| 2 | BandpassNotch | 64.78 | +0.27 | -0.32 | 40.00 | -- |
| 3 | ResCNN | 64.56 | +0.05 | -1.24 | 60.00 | -- |
| 4 | Identity | 64.52 | +0.00 | +0.00 | 0.00 | -- |
| 5 | EEGIFNet | 64.47 | -0.04 | -1.19 | 60.00 | -- |
| 6 | SimpleCNN | 64.33 | -0.19 | -1.31 | 60.00 | -- |
| 7 | WaveletBayes | 64.16 | -0.36 | +0.00 | 100.00 | -- |
| 8 | ASR | 64.06 | -0.46 | -0.60 | 40.00 | -- |
| 9 | CT_DCENet | 63.63 | -0.88 | -1.89 | 100.00 | -- |

## MI / openbmi_mi (zero_cal) — IFNet [MI] | denoiser_aware | native (n=5)
Clean baseline: **71.89%** | Raw noisy: **65.71%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 68.18 | +2.47 | -0.19 | 0.00 | -- |
| 2 | EEGIFNet | 67.53 | +1.84 | -1.26 | 0.00 | -- |
| 3 | ResCNN | 67.41 | +2.38 | -0.69 | 0.00 | -- |
| 4 | SimpleCNN | 67.20 | +1.91 | -0.66 | 0.00 | -- |
| 5 | CT_DCENet | 66.55 | +1.07 | -1.70 | 0.00 | -- |

## MI / openbmi_mi (zero_cal) — IFNet [MI] | frozen_clean | native (n=5)
Clean baseline: **73.04%** | Raw noisy: **64.46%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGIFNet | 67.23 | +2.77 | -1.67 | 0.00 | -- |
| 2 | EEGDnet | 66.90 | +2.44 | -1.26 | 0.00 | -- |
| 3 | ResCNN | 66.65 | +2.18 | -1.98 | 0.00 | -- |
| 4 | SimpleCNN | 66.27 | +1.80 | -1.96 | 0.00 | -- |
| 5 | CT_DCENet | 65.77 | +1.30 | -3.03 | 0.00 | -- |
| 6 | ASR | 64.51 | +0.05 | -0.97 | 20.00 | -- |
| 7 | BandpassNotch | 64.50 | +0.04 | -0.11 | 20.00 | -- |
| 8 | Identity | 64.46 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 64.33 | -0.13 | -0.37 | 80.00 | -- |

## MI / openbmi_mi (zero_cal) — IFNet [MI] | noise_augmented | native (n=5)
Clean baseline: **70.47%** | Raw noisy: **66.81%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 66.91 | +0.10 | -0.02 | 60.00 | -- |
| 2 | BandpassNotch | 66.87 | +0.05 | +0.22 | 40.00 | -- |
| 3 | Identity | 66.81 | +0.00 | +0.00 | 0.00 | -- |
| 4 | WaveletBayes | 66.70 | -0.11 | +0.26 | 60.00 | -- |
| 5 | ResCNN | 66.60 | -0.21 | -0.49 | 80.00 | -- |
| 6 | EEGIFNet | 66.58 | -0.23 | -0.75 | 60.00 | -- |
| 7 | SimpleCNN | 66.44 | -0.37 | -0.55 | 80.00 | -- |
| 8 | ASR | 66.30 | -0.51 | -0.21 | 40.00 | -- |
| 9 | CT_DCENet | 65.69 | -1.12 | -1.49 | 80.00 | -- |

## SLEEP / mass_ss3 (subject_wise) — AttnSleep [sleep5] | denoiser_aware | generic (n=31)
Clean baseline: **68.75%** | Raw noisy: **42.07%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 61.35 | +19.28 | -6.67 | 0.00 | 0.0000*** |
| 2 | ResCNN | 59.04 | +17.56 | -6.86 | 0.00 | 0.0000*** |
| 3 | SimpleCNN | 57.59 | +16.76 | -8.02 | 0.00 | 0.0000*** |
| 4 | EEGIFNet | 56.74 | +15.53 | -8.18 | 0.00 | 0.0000*** |
| 5 | CT_DCENet | 55.28 | +13.74 | -8.32 | 0.00 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — AttnSleep [sleep5] | denoiser_aware | residual_alpha0.5 (n=31)
Clean baseline: **68.26%** | Raw noisy: **41.48%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 47.82 | +6.35 | -2.49 | 0.00 | 0.0000*** |
| 2 | SimpleCNN | 47.57 | +6.73 | -2.12 | 3.23 | 0.0000*** |
| 3 | EEGIFNet | 47.40 | +6.18 | -3.49 | 6.45 | 0.0000*** |
| 4 | EEGDnet | 47.06 | +4.99 | -2.17 | 12.90 | 0.0000*** |
| 5 | CT_DCENet | 46.44 | +4.90 | -3.02 | 16.13 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — AttnSleep [sleep5] | frozen_clean | generic (n=31)
Clean baseline: **68.35%** | Raw noisy: **39.94%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 43.47 | +3.53 | -0.79 | 6.45 | 0.0000*** |
| 2 | Identity | 39.94 | +0.00 | +0.00 | 0.00 | -- |
| 3 | EEGDnet | 38.22 | -1.71 | -25.19 | 61.29 | 0.1757 |
| 4 | WaveletBayes | 38.09 | -1.85 | -2.10 | 74.19 | 0.0001*** |
| 5 | ResCNN | 32.49 | -7.45 | -31.19 | 90.32 | 0.0000*** |
| 6 | SimpleCNN | 32.14 | -7.80 | -32.47 | 90.32 | 0.0000*** |
| 7 | EEGIFNet | 22.68 | -17.26 | -39.02 | 100.00 | 0.0000*** |
| 8 | CT_DCENet | 20.69 | -19.25 | -42.04 | 100.00 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — AttnSleep [sleep5] | frozen_clean | residual_alpha0.5 (n=31)
Clean baseline: **68.35%** | Raw noisy: **39.94%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 44.75 | +4.82 | -6.34 | 9.68 | 0.0000*** |
| 2 | SimpleCNN | 44.13 | +4.19 | -6.60 | 12.90 | 0.0000*** |
| 3 | EEGDnet | 44.09 | +4.15 | -4.22 | 12.90 | 0.0000*** |
| 4 | BandpassNotch | 42.58 | +2.64 | -0.28 | 3.23 | 0.0000*** |
| 5 | EEGIFNet | 41.67 | +1.73 | -7.94 | 38.71 | 0.1054 |
| 6 | Identity | 39.94 | +0.00 | +0.00 | 0.00 | -- |
| 7 | CT_DCENet | 39.90 | -0.04 | -9.15 | 51.61 | 0.9461 |
| 8 | WaveletBayes | 39.13 | -0.81 | -0.81 | 70.97 | 0.0035** |

## SLEEP / mass_ss3 (subject_wise) — AttnSleep [sleep5] | noise_augmented | generic (n=31)
Clean baseline: **69.32%** | Raw noisy: **60.62%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 60.62 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 59.39 | -1.23 | -0.53 | 58.06 | 0.0187* |
| 3 | WaveletBayes | 57.23 | -3.39 | -3.27 | 90.32 | 0.0000*** |
| 4 | EEGDnet | 44.48 | -16.14 | -22.43 | 100.00 | 0.0000*** |
| 5 | ResCNN | 36.59 | -24.03 | -29.38 | 100.00 | 0.0000*** |
| 6 | SimpleCNN | 35.43 | -25.19 | -30.98 | 100.00 | 0.0000*** |
| 7 | EEGIFNet | 26.84 | -33.78 | -37.47 | 100.00 | 0.0000*** |
| 8 | CT_DCENet | 23.75 | -36.87 | -41.01 | 100.00 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — AttnSleep [sleep5] | noise_augmented | residual_alpha0.5 (n=31)
Clean baseline: **69.32%** | Raw noisy: **60.62%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 60.62 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 60.49 | -0.13 | -0.15 | 48.39 | 1.0000 |
| 3 | EEGDnet | 60.30 | -0.31 | -2.95 | 54.84 | 1.0000 |
| 4 | WaveletBayes | 59.64 | -0.98 | -1.06 | 67.74 | 0.0622 |
| 5 | ResCNN | 59.31 | -1.31 | -5.27 | 64.52 | 0.7917 |
| 6 | SimpleCNN | 58.66 | -1.96 | -5.64 | 64.52 | 0.1423 |
| 7 | EEGIFNet | 57.63 | -2.99 | -6.26 | 67.74 | 0.0584 |
| 8 | CT_DCENet | 55.42 | -5.20 | -8.08 | 80.65 | 0.0001*** |

## SLEEP / mass_ss3 (subject_wise) — DeepSleepNet [sleep5] | denoiser_aware | generic (n=31)
Clean baseline: **78.02%** | Raw noisy: **40.70%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 70.44 | +29.74 | -6.97 | 0.00 | 0.0000*** |
| 2 | SimpleCNN | 67.47 | +28.17 | -8.30 | 0.00 | 0.0000*** |
| 3 | EEGIFNet | 67.30 | +29.11 | -8.64 | 0.00 | 0.0000*** |
| 4 | ResCNN | 67.26 | +27.48 | -9.38 | 0.00 | 0.0000*** |
| 5 | CT_DCENet | 65.12 | +28.04 | -13.01 | 0.00 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — DeepSleepNet [sleep5] | denoiser_aware | residual_alpha0.2 (n=31)
Clean baseline: **78.02%** | Raw noisy: **40.70%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 46.59 | +5.89 | -0.24 | 0.00 | 0.0000*** |
| 2 | ResCNN | 45.56 | +5.78 | -0.38 | 0.00 | 0.0000*** |
| 3 | SimpleCNN | 44.52 | +5.21 | -0.57 | 0.00 | 0.0000*** |
| 4 | EEGIFNet | 43.32 | +5.13 | -0.82 | 3.23 | 0.0000*** |
| 5 | CT_DCENet | 41.73 | +4.64 | -0.22 | 0.00 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — DeepSleepNet [sleep5] | frozen_clean | generic (n=31)
Clean baseline: **78.51%** | Raw noisy: **41.66%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 47.22 | +5.56 | -1.13 | 0.00 | 0.0000*** |
| 2 | Identity | 41.66 | +0.00 | +0.00 | 0.00 | -- |
| 3 | EEGDnet | 40.64 | -1.02 | -33.91 | 51.61 | 0.5043 |
| 4 | WaveletBayes | 40.23 | -1.43 | -2.18 | 87.10 | 0.0000*** |
| 5 | ResCNN | 31.37 | -10.29 | -40.65 | 100.00 | 0.0000*** |
| 6 | SimpleCNN | 30.75 | -10.91 | -42.19 | 96.77 | 0.0000*** |
| 7 | EEGIFNet | 19.64 | -22.02 | -51.82 | 100.00 | 0.0000*** |
| 8 | CT_DCENet | 13.79 | -27.88 | -57.74 | 100.00 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — DeepSleepNet [sleep5] | frozen_clean | residual_alpha0.2 (n=31)
Clean baseline: **78.51%** | Raw noisy: **41.66%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 46.48 | +4.81 | -0.79 | 0.00 | 0.0000*** |
| 2 | EEGDnet | 46.35 | +4.69 | -0.61 | 0.00 | 0.0000*** |
| 3 | SimpleCNN | 46.27 | +4.61 | -0.84 | 0.00 | 0.0000*** |
| 4 | EEGIFNet | 45.63 | +3.97 | -0.95 | 0.00 | 0.0000*** |
| 5 | CT_DCENet | 44.97 | +3.31 | -0.92 | 3.23 | 0.0000*** |
| 6 | BandpassNotch | 43.30 | +1.63 | -0.07 | 0.00 | 0.0000*** |
| 7 | WaveletBayes | 41.83 | +0.17 | -0.11 | 25.81 | 0.0041** |
| 8 | Identity | 41.66 | +0.00 | +0.00 | 0.00 | -- |

## SLEEP / mass_ss3 (subject_wise) — DeepSleepNet [sleep5] | noise_augmented | generic (n=31)
Clean baseline: **77.69%** | Raw noisy: **65.47%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 65.47 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 63.54 | -1.94 | -0.71 | 74.19 | 0.0001*** |
| 3 | WaveletBayes | 61.29 | -4.18 | -1.96 | 93.55 | 0.0000*** |
| 4 | EEGDnet | 41.64 | -23.83 | -33.54 | 100.00 | 0.0000*** |
| 5 | ResCNN | 35.67 | -29.80 | -38.65 | 100.00 | 0.0000*** |
| 6 | SimpleCNN | 34.84 | -30.63 | -40.04 | 100.00 | 0.0000*** |
| 7 | EEGIFNet | 25.29 | -40.19 | -48.38 | 100.00 | 0.0000*** |
| 8 | CT_DCENet | 20.59 | -44.88 | -52.43 | 100.00 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — DeepSleepNet [sleep5] | noise_augmented | residual_alpha0.2 (n=31)
Clean baseline: **77.69%** | Raw noisy: **65.47%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 67.23 | +1.75 | -0.61 | 12.90 | 0.0000*** |
| 2 | EEGIFNet | 67.20 | +1.72 | -0.95 | 12.90 | 0.0000*** |
| 3 | ResCNN | 67.18 | +1.71 | -0.75 | 9.68 | 0.0000*** |
| 4 | SimpleCNN | 67.10 | +1.62 | -0.76 | 12.90 | 0.0000*** |
| 5 | CT_DCENet | 66.67 | +1.19 | -0.95 | 29.03 | 0.0019** |
| 6 | Identity | 65.47 | +0.00 | +0.00 | 0.00 | -- |
| 7 | BandpassNotch | 65.45 | -0.03 | +0.04 | 48.39 | 0.9769 |
| 8 | WaveletBayes | 65.26 | -0.21 | +0.03 | 51.61 | 0.3267 |

## SLEEP / sleepedf78 (cross_night) — AttnSleep [sleep5] | denoiser_aware | generic (n=75)
Clean baseline: **48.18%** | Raw noisy: **32.51%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 39.85 | +7.35 | -5.78 | 4.00 | 0.0000*** |
| 2 | ResCNN | 38.65 | +5.49 | -6.90 | 6.67 | 0.0000*** |
| 3 | SimpleCNN | 37.87 | +4.81 | -7.60 | 10.67 | 0.0000*** |
| 4 | EEGIFNet | 36.13 | +3.25 | -8.69 | 13.33 | 0.0000*** |
| 5 | CT_DCENet | 35.09 | +1.72 | -10.33 | 32.00 | 0.0001*** |

## SLEEP / sleepedf78 (cross_night) — AttnSleep [sleep5] | denoiser_aware | residual_alpha0.5 (n=75)
Clean baseline: **48.51%** | Raw noisy: **33.15%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 38.70 | +5.55 | -0.40 | 0.00 | 0.0000*** |
| 2 | SimpleCNN | 38.20 | +5.14 | -0.71 | 0.00 | 0.0000*** |
| 3 | EEGIFNet | 37.60 | +4.72 | -0.54 | 0.00 | 0.0000*** |
| 4 | CT_DCENet | 37.55 | +4.19 | -0.84 | 1.33 | 0.0000*** |
| 5 | EEGDnet | 37.28 | +4.78 | -0.27 | 0.00 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — AttnSleep [sleep5] | frozen_clean | generic (n=75)
Clean baseline: **52.30%** | Raw noisy: **32.87%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 33.43 | +0.57 | -2.33 | 37.33 | 0.0037** |
| 2 | Identity | 32.87 | +0.00 | +0.00 | 0.00 | -- |
| 3 | WaveletBayes | 29.71 | -3.16 | -5.27 | 94.67 | 0.0000*** |
| 4 | EEGDnet | 24.89 | -7.98 | -24.85 | 78.67 | 0.0000*** |
| 5 | ResCNN | 24.75 | -8.12 | -24.36 | 89.33 | 0.0000*** |
| 6 | SimpleCNN | 24.72 | -8.15 | -24.79 | 89.33 | 0.0000*** |
| 7 | EEGIFNet | 23.22 | -9.64 | -26.14 | 94.67 | 0.0000*** |
| 8 | CT_DCENet | 19.88 | -12.98 | -30.31 | 98.67 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — AttnSleep [sleep5] | frozen_clean | residual_alpha0.5 (n=75)
Clean baseline: **52.30%** | Raw noisy: **32.87%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 37.48 | +4.61 | -3.45 | 9.33 | 0.0000*** |
| 2 | SimpleCNN | 37.38 | +4.52 | -3.51 | 10.67 | 0.0000*** |
| 3 | EEGIFNet | 36.97 | +4.11 | -3.53 | 13.33 | 0.0000*** |
| 4 | EEGDnet | 36.08 | +3.21 | -3.97 | 22.67 | 0.0000*** |
| 5 | CT_DCENet | 35.91 | +3.05 | -4.31 | 17.33 | 0.0000*** |
| 6 | BandpassNotch | 33.60 | +0.74 | -1.15 | 24.00 | 0.0000*** |
| 7 | Identity | 32.87 | +0.00 | +0.00 | 0.00 | -- |
| 8 | WaveletBayes | 31.24 | -1.62 | -2.47 | 93.33 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — AttnSleep [sleep5] | noise_augmented | generic (n=75)
Clean baseline: **51.13%** | Raw noisy: **39.57%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 39.57 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 38.20 | -1.37 | -1.99 | 78.67 | 0.0000*** |
| 3 | WaveletBayes | 36.66 | -2.90 | -4.21 | 97.33 | 0.0000*** |
| 4 | ResCNN | 27.58 | -11.99 | -20.86 | 98.67 | 0.0000*** |
| 5 | SimpleCNN | 27.48 | -12.09 | -21.21 | 97.33 | 0.0000*** |
| 6 | EEGDnet | 27.07 | -12.50 | -21.56 | 97.33 | 0.0000*** |
| 7 | EEGIFNet | 27.06 | -12.50 | -22.19 | 98.67 | 0.0000*** |
| 8 | CT_DCENet | 23.35 | -16.22 | -25.85 | 100.00 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — AttnSleep [sleep5] | noise_augmented | residual_alpha0.5 (n=75)
Clean baseline: **51.13%** | Raw noisy: **39.57%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGIFNet | 41.54 | +1.97 | -2.06 | 12.00 | 0.0000*** |
| 2 | ResCNN | 41.38 | +1.81 | -2.53 | 21.33 | 0.0000*** |
| 3 | SimpleCNN | 41.32 | +1.75 | -2.54 | 21.33 | 0.0000*** |
| 4 | CT_DCENet | 40.66 | +1.10 | -2.72 | 22.67 | 0.0001*** |
| 5 | EEGDnet | 40.56 | +1.00 | -2.58 | 32.00 | 0.0020** |
| 6 | Identity | 39.57 | +0.00 | +0.00 | 0.00 | -- |
| 7 | BandpassNotch | 39.10 | -0.47 | -1.08 | 61.33 | 0.0049** |
| 8 | WaveletBayes | 38.15 | -1.42 | -1.96 | 93.33 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — DeepSleepNet [sleep5] | denoiser_aware | generic (n=75)
Clean baseline: **68.60%** | Raw noisy: **43.06%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 42.87 | -0.20 | -23.85 | 52.00 | 0.7275 |
| 2 | SimpleCNN | 40.06 | -3.00 | -24.99 | 66.67 | 0.0014** |
| 3 | ResCNN | 39.64 | -3.05 | -25.61 | 70.67 | 0.0002*** |
| 4 | EEGIFNet | 36.27 | -7.52 | -30.19 | 86.67 | 0.0000*** |
| 5 | CT_DCENet | 32.07 | -11.24 | -32.74 | 97.33 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — DeepSleepNet [sleep5] | denoiser_aware | residual_alpha0.2 (n=75)
Clean baseline: **68.28%** | Raw noisy: **43.79%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGIFNet | 46.95 | +3.15 | -0.48 | 1.33 | 0.0000*** |
| 2 | SimpleCNN | 46.87 | +3.82 | -0.63 | 1.33 | 0.0000*** |
| 3 | ResCNN | 46.66 | +3.97 | -0.57 | 0.00 | 0.0000*** |
| 4 | EEGDnet | 46.20 | +3.13 | -0.67 | 2.67 | 0.0000*** |
| 5 | CT_DCENet | 46.12 | +2.81 | -0.74 | 1.33 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — DeepSleepNet [sleep5] | frozen_clean | generic (n=75)
Clean baseline: **69.71%** | Raw noisy: **41.94%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 43.18 | +1.24 | -2.17 | 36.00 | 0.0043** |
| 2 | Identity | 41.94 | +0.00 | +0.00 | 0.00 | -- |
| 3 | WaveletBayes | 37.63 | -4.31 | -3.80 | 96.00 | 0.0000*** |
| 4 | EEGDnet | 28.59 | -13.35 | -37.58 | 94.67 | 0.0000*** |
| 5 | ResCNN | 28.11 | -13.83 | -36.62 | 98.67 | 0.0000*** |
| 6 | SimpleCNN | 28.03 | -13.91 | -36.96 | 98.67 | 0.0000*** |
| 7 | EEGIFNet | 23.18 | -18.76 | -42.54 | 98.67 | 0.0000*** |
| 8 | CT_DCENet | 20.34 | -21.60 | -46.43 | 100.00 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — DeepSleepNet [sleep5] | frozen_clean | residual_alpha0.2 (n=75)
Clean baseline: **69.71%** | Raw noisy: **41.94%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 45.90 | +3.96 | -0.57 | 1.33 | 0.0000*** |
| 2 | SimpleCNN | 45.75 | +3.81 | -0.56 | 1.33 | 0.0000*** |
| 3 | EEGDnet | 45.37 | +3.43 | -0.71 | 2.67 | 0.0000*** |
| 4 | EEGIFNet | 45.26 | +3.32 | -0.62 | 2.67 | 0.0000*** |
| 5 | CT_DCENet | 44.93 | +2.99 | -0.57 | 5.33 | 0.0000*** |
| 6 | BandpassNotch | 42.94 | +1.00 | -0.23 | 16.00 | 0.0000*** |
| 7 | Identity | 41.94 | +0.00 | +0.00 | 0.00 | -- |
| 8 | WaveletBayes | 41.43 | -0.51 | -0.26 | 82.67 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — DeepSleepNet [sleep5] | noise_augmented | generic (n=75)
Clean baseline: **70.06%** | Raw noisy: **46.18%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 46.18 | +0.01 | -1.62 | 48.00 | 0.9033 |
| 2 | Identity | 46.18 | +0.00 | +0.00 | 0.00 | -- |
| 3 | WaveletBayes | 42.78 | -3.39 | -2.38 | 93.33 | 0.0000*** |
| 4 | SimpleCNN | 29.49 | -16.69 | -35.95 | 100.00 | 0.0000*** |
| 5 | EEGDnet | 29.45 | -16.72 | -37.13 | 100.00 | 0.0000*** |
| 6 | ResCNN | 29.29 | -16.89 | -35.84 | 100.00 | 0.0000*** |
| 7 | EEGIFNet | 25.77 | -20.40 | -41.05 | 100.00 | 0.0000*** |
| 8 | CT_DCENet | 22.46 | -23.71 | -44.87 | 100.00 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — DeepSleepNet [sleep5] | noise_augmented | residual_alpha0.2 (n=75)
Clean baseline: **70.06%** | Raw noisy: **46.18%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 49.70 | +3.52 | -0.71 | 1.33 | 0.0000*** |
| 2 | SimpleCNN | 49.54 | +3.36 | -0.74 | 1.33 | 0.0000*** |
| 3 | EEGDnet | 49.06 | +2.88 | -0.83 | 4.00 | 0.0000*** |
| 4 | EEGIFNet | 49.04 | +2.87 | -0.74 | 2.67 | 0.0000*** |
| 5 | CT_DCENet | 48.73 | +2.56 | -0.75 | 4.00 | 0.0000*** |
| 6 | BandpassNotch | 46.92 | +0.74 | -0.14 | 24.00 | 0.0000*** |
| 7 | Identity | 46.18 | +0.00 | +0.00 | 0.00 | -- |
| 8 | WaveletBayes | 45.83 | -0.34 | -0.07 | 77.33 | 0.0000*** |

## SLEEP / sleepedf78 (subject_wise) — AttnSleep [sleep5] | denoiser_aware | generic (n=10)
Clean baseline: **62.10%** | Raw noisy: **42.48%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 55.18 | +12.70 | -5.58 | 0.00 | 0.0098** |
| 2 | SimpleCNN | 51.77 | +8.41 | -10.08 | 0.00 | 0.0098** |
| 3 | EEGIFNet | 51.74 | +9.52 | -8.30 | 0.00 | 0.0098** |
| 4 | ResCNN | 51.56 | +9.24 | -8.13 | 0.00 | 0.0098** |
| 5 | CT_DCENet | 50.87 | +8.85 | -7.69 | 0.00 | 0.0098** |

## SLEEP / sleepedf78 (subject_wise) — AttnSleep [sleep5] | denoiser_aware | residual_alpha0.5 (n=10)
Clean baseline: **64.14%** | Raw noisy: **43.36%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | SimpleCNN | 50.22 | +6.86 | -0.57 | 0.00 | 0.0098** |
| 2 | ResCNN | 49.64 | +7.33 | -0.08 | 0.00 | 0.0098** |
| 3 | CT_DCENet | 47.70 | +5.68 | -0.27 | 0.00 | 0.0098** |
| 4 | EEGIFNet | 47.46 | +5.24 | -0.08 | 10.00 | 0.0117* |
| 5 | EEGDnet | 46.41 | +3.93 | +0.77 | 10.00 | 0.0195* |

## SLEEP / sleepedf78 (subject_wise) — AttnSleep [sleep5] | frozen_clean | generic (n=10)
Clean baseline: **62.87%** | Raw noisy: **41.57%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 41.57 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 39.05 | -2.53 | -2.73 | 90.00 | 0.0137* |
| 3 | WaveletBayes | 36.40 | -5.17 | -5.70 | 100.00 | 0.0137* |
| 4 | EEGDnet | 29.86 | -11.71 | -27.07 | 100.00 | 0.0137* |
| 5 | ResCNN | 29.42 | -12.16 | -26.73 | 90.00 | 0.0137* |
| 6 | SimpleCNN | 28.18 | -13.40 | -27.54 | 100.00 | 0.0137* |
| 7 | EEGIFNet | 27.01 | -14.57 | -30.45 | 100.00 | 0.0137* |
| 8 | CT_DCENet | 20.73 | -20.84 | -37.29 | 100.00 | 0.0137* |

## SLEEP / sleepedf78 (subject_wise) — AttnSleep [sleep5] | frozen_clean | residual_alpha0.5 (n=10)
Clean baseline: **62.87%** | Raw noisy: **41.57%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 46.39 | +4.81 | -1.24 | 10.00 | 0.0352* |
| 2 | EEGIFNet | 46.18 | +4.61 | -1.70 | 10.00 | 0.0684 |
| 3 | SimpleCNN | 45.87 | +4.30 | -1.44 | 10.00 | 0.1094 |
| 4 | EEGDnet | 45.28 | +3.71 | -1.29 | 10.00 | 0.1113 |
| 5 | CT_DCENet | 43.94 | +2.36 | -2.54 | 10.00 | 0.1113 |
| 6 | Identity | 41.57 | +0.00 | +0.00 | 0.00 | -- |
| 7 | BandpassNotch | 40.70 | -0.88 | -1.19 | 70.00 | 0.1113 |
| 8 | WaveletBayes | 38.87 | -2.70 | -2.47 | 100.00 | 0.0137* |

## SLEEP / sleepedf78 (subject_wise) — AttnSleep [sleep5] | noise_augmented | generic (n=10)
Clean baseline: **64.94%** | Raw noisy: **55.43%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 55.43 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 50.77 | -4.66 | -2.61 | 100.00 | 0.0137* |
| 3 | WaveletBayes | 50.71 | -4.73 | -4.39 | 100.00 | 0.0137* |
| 4 | EEGDnet | 33.21 | -22.22 | -26.70 | 100.00 | 0.0137* |
| 5 | ResCNN | 31.37 | -24.06 | -27.68 | 100.00 | 0.0137* |
| 6 | SimpleCNN | 29.76 | -25.67 | -28.52 | 100.00 | 0.0137* |
| 7 | EEGIFNet | 29.18 | -26.25 | -31.07 | 100.00 | 0.0137* |
| 8 | CT_DCENet | 20.39 | -35.04 | -38.93 | 100.00 | 0.0137* |

## SLEEP / sleepedf78 (subject_wise) — AttnSleep [sleep5] | noise_augmented | residual_alpha0.5 (n=10)
Clean baseline: **64.94%** | Raw noisy: **55.43%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 55.85 | +0.42 | -2.09 | 50.00 | 1.0000 |
| 2 | EEGIFNet | 55.85 | +0.42 | -2.02 | 50.00 | 1.0000 |
| 3 | EEGDnet | 55.44 | +0.00 | -1.99 | 60.00 | 1.0000 |
| 4 | Identity | 55.43 | +0.00 | +0.00 | 0.00 | -- |
| 5 | SimpleCNN | 55.24 | -0.19 | -2.43 | 50.00 | 1.0000 |
| 6 | CT_DCENet | 53.61 | -1.82 | -3.62 | 60.00 | 1.0000 |
| 7 | WaveletBayes | 53.44 | -1.99 | -1.81 | 80.00 | 0.0586 |
| 8 | BandpassNotch | 53.18 | -2.25 | -1.18 | 90.00 | 0.0410* |

## SLEEP / sleepedf78 (subject_wise) — DeepSleepNet [sleep5] | denoiser_aware | generic (n=10)
Clean baseline: **72.67%** | Raw noisy: **44.21%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 63.42 | +19.20 | -8.74 | 0.00 | 0.0098** |
| 2 | EEGIFNet | 58.28 | +12.22 | -12.58 | 0.00 | 0.0098** |
| 3 | ResCNN | 58.06 | +12.65 | -12.64 | 0.00 | 0.0098** |
| 4 | SimpleCNN | 57.35 | +12.73 | -14.30 | 0.00 | 0.0098** |
| 5 | CT_DCENet | 56.25 | +11.54 | -13.82 | 0.00 | 0.0098** |

## SLEEP / sleepedf78 (subject_wise) — DeepSleepNet [sleep5] | denoiser_aware | residual_alpha0.2 (n=10)
Clean baseline: **72.82%** | Raw noisy: **46.06%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGIFNet | 50.29 | +4.22 | -0.10 | 0.00 | 0.0098** |
| 2 | ResCNN | 49.99 | +4.58 | -0.13 | 0.00 | 0.0098** |
| 3 | SimpleCNN | 49.62 | +5.01 | -0.11 | 0.00 | 0.0098** |
| 4 | EEGDnet | 48.98 | +4.77 | +0.18 | 0.00 | 0.0098** |
| 5 | CT_DCENet | 48.32 | +3.61 | -0.01 | 0.00 | 0.0098** |

## SLEEP / sleepedf78 (subject_wise) — DeepSleepNet [sleep5] | frozen_clean | generic (n=10)
Clean baseline: **73.84%** | Raw noisy: **46.23%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 47.92 | +1.69 | -2.19 | 30.00 | 0.1934 |
| 2 | Identity | 46.23 | +0.00 | +0.00 | 0.00 | -- |
| 3 | WaveletBayes | 42.60 | -3.64 | -1.88 | 100.00 | 0.0137* |
| 4 | EEGDnet | 31.64 | -14.59 | -37.70 | 100.00 | 0.0137* |
| 5 | ResCNN | 31.30 | -14.93 | -37.10 | 100.00 | 0.0137* |
| 6 | SimpleCNN | 31.04 | -15.19 | -37.67 | 100.00 | 0.0137* |
| 7 | EEGIFNet | 24.69 | -21.54 | -44.69 | 100.00 | 0.0137* |
| 8 | CT_DCENet | 21.75 | -24.48 | -48.37 | 100.00 | 0.0137* |

## SLEEP / sleepedf78 (subject_wise) — DeepSleepNet [sleep5] | frozen_clean | residual_alpha0.2 (n=10)
Clean baseline: **73.84%** | Raw noisy: **46.23%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 50.26 | +4.02 | -0.22 | 0.00 | 0.0137* |
| 2 | SimpleCNN | 50.11 | +3.88 | -0.22 | 0.00 | 0.0137* |
| 3 | EEGDnet | 49.84 | +3.61 | -0.24 | 0.00 | 0.0137* |
| 4 | EEGIFNet | 49.49 | +3.26 | -0.23 | 0.00 | 0.0137* |
| 5 | CT_DCENet | 49.16 | +2.93 | -0.16 | 0.00 | 0.0137* |
| 6 | BandpassNotch | 47.43 | +1.20 | -0.27 | 0.00 | 0.0137* |
| 7 | Identity | 46.23 | +0.00 | +0.00 | 0.00 | -- |
| 8 | WaveletBayes | 45.81 | -0.42 | -0.02 | 100.00 | 0.0137* |

## SLEEP / sleepedf78 (subject_wise) — DeepSleepNet [sleep5] | noise_augmented | generic (n=10)
Clean baseline: **73.73%** | Raw noisy: **63.43%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 63.43 | +0.00 | +0.00 | 0.00 | -- |
| 2 | WaveletBayes | 59.19 | -4.24 | -2.70 | 100.00 | 0.0137* |
| 3 | BandpassNotch | 56.96 | -6.48 | -1.63 | 100.00 | 0.0137* |
| 4 | EEGDnet | 32.48 | -30.96 | -37.48 | 100.00 | 0.0137* |
| 5 | ResCNN | 31.13 | -32.30 | -36.80 | 100.00 | 0.0137* |
| 6 | SimpleCNN | 31.06 | -32.38 | -37.37 | 100.00 | 0.0137* |
| 7 | EEGIFNet | 23.76 | -39.67 | -45.52 | 100.00 | 0.0137* |
| 8 | CT_DCENet | 21.82 | -41.62 | -48.16 | 100.00 | 0.0137* |

## SLEEP / sleepedf78 (subject_wise) — DeepSleepNet [sleep5] | noise_augmented | residual_alpha0.2 (n=10)
Clean baseline: **73.73%** | Raw noisy: **63.43%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 64.80 | +1.37 | -0.33 | 10.00 | 0.0273* |
| 2 | SimpleCNN | 64.67 | +1.24 | -0.33 | 10.00 | 0.0352* |
| 3 | EEGDnet | 64.64 | +1.21 | -0.37 | 10.00 | 0.0488* |
| 4 | EEGIFNet | 64.59 | +1.16 | -0.38 | 10.00 | 0.0488* |
| 5 | CT_DCENet | 64.26 | +0.83 | -0.27 | 20.00 | 0.1465 |
| 6 | Identity | 63.43 | +0.00 | +0.00 | 0.00 | -- |
| 7 | BandpassNotch | 63.23 | -0.21 | -0.22 | 70.00 | 0.4648 |
| 8 | WaveletBayes | 63.14 | -0.29 | -0.23 | 50.00 | 0.4648 |

## SSVEP / ssvep_bench (cross_block) — CNNFormer [SSVEP40] | denoiser_aware | native (n=35)
Clean baseline: **56.43%** | Raw noisy: **48.65%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 47.89 | -0.76 | -5.75 | 54.29 | 0.4222 |
| 2 | EEGIFNet | 45.11 | -3.69 | -8.18 | 85.71 | 0.0000*** |
| 3 | ResCNN | 44.12 | -6.61 | -12.54 | 85.71 | 0.0000*** |
| 4 | SimpleCNN | 39.32 | -9.53 | -15.64 | 91.43 | 0.0000*** |
| 5 | CT_DCENet | 37.69 | -10.11 | -17.34 | 94.29 | 0.0000*** |

## SSVEP / ssvep_bench (cross_block) — CNNFormer [SSVEP40] | frozen_clean | native (n=35)
Clean baseline: **67.14%** | Raw noisy: **57.74%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 57.93 | +0.19 | -0.07 | 45.71 | 0.4898 |
| 2 | Identity | 57.74 | +0.00 | +0.00 | 0.00 | -- |
| 3 | ASR | 56.28 | -1.46 | -0.71 | 62.86 | 0.4898 |
| 4 | EEGDnet | 54.21 | -3.53 | -9.09 | 71.43 | 0.0029** |
| 5 | WaveletBayes | 52.25 | -5.49 | -6.36 | 82.86 | 0.0000*** |
| 6 | EEGIFNet | 49.64 | -8.10 | -13.88 | 94.29 | 0.0000*** |
| 7 | ResCNN | 46.09 | -11.65 | -18.62 | 91.43 | 0.0000*** |
| 8 | SimpleCNN | 42.86 | -14.88 | -22.18 | 94.29 | 0.0000*** |
| 9 | CT_DCENet | 36.75 | -20.99 | -28.91 | 94.29 | 0.0000*** |

## SSVEP / ssvep_bench (cross_block) — CNNFormer [SSVEP40] | noise_augmented | native (n=35)
Clean baseline: **63.71%** | Raw noisy: **57.00%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 57.09 | +0.09 | -0.57 | 34.29 | 0.2381 |
| 2 | Identity | 57.00 | +0.00 | +0.00 | 0.00 | -- |
| 3 | ASR | 54.40 | -2.60 | -0.50 | 74.29 | 0.0018** |
| 4 | WaveletBayes | 51.82 | -5.18 | -5.64 | 88.57 | 0.0000*** |
| 5 | EEGDnet | 51.78 | -5.22 | -8.95 | 88.57 | 0.0000*** |
| 6 | EEGIFNet | 47.83 | -9.18 | -12.82 | 97.14 | 0.0000*** |
| 7 | ResCNN | 44.84 | -12.16 | -16.93 | 97.14 | 0.0000*** |
| 8 | SimpleCNN | 40.50 | -16.50 | -21.36 | 97.14 | 0.0000*** |
| 9 | CT_DCENet | 35.75 | -21.26 | -26.00 | 97.14 | 0.0000*** |

## SSVEP / ssvep_bench (cross_block) — FBCCA [SSVEP40] | frozen_clean | native (n=35)
Clean baseline: **62.50%** | Raw noisy: **59.77%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 59.87 | +0.11 | +0.07 | 48.57 | 1.0000 |
| 2 | Identity | 59.77 | +0.00 | +0.00 | 0.00 | -- |
| 3 | ASR | 59.53 | -0.24 | +0.21 | 54.29 | 1.0000 |
| 4 | WaveletBayes | 51.41 | -8.36 | -8.00 | 91.43 | 0.0000*** |
| 5 | EEGDnet | 46.36 | -13.41 | -15.23 | 94.29 | 0.0000*** |
| 6 | EEGIFNet | 43.11 | -16.66 | -16.07 | 100.00 | 0.0000*** |
| 7 | ResCNN | 37.78 | -21.99 | -22.36 | 100.00 | 0.0000*** |
| 8 | SimpleCNN | 36.53 | -23.24 | -24.09 | 100.00 | 0.0000*** |
| 9 | CT_DCENet | 30.31 | -29.46 | -30.62 | 100.00 | 0.0000*** |

## SSVEP / ssvep_bench (cross_block) — SSVEPformer [SSVEP40] | frozen_clean | native (n=35)
Clean baseline: **81.07%** | Raw noisy: **76.40%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 76.49 | +0.09 | +0.00 | 42.86 | 0.9346 |
| 2 | Identity | 76.40 | +0.00 | +0.00 | 0.00 | -- |
| 3 | ASR | 76.32 | -0.09 | +0.07 | 54.29 | 0.9346 |
| 4 | EEGDnet | 73.34 | -3.06 | -4.45 | 74.29 | 0.0075** |
| 5 | WaveletBayes | 72.97 | -3.43 | -3.79 | 85.71 | 0.0000*** |
| 6 | EEGIFNet | 70.73 | -5.68 | -6.16 | 100.00 | 0.0000*** |
| 7 | ResCNN | 68.11 | -8.29 | -9.59 | 97.14 | 0.0000*** |
| 8 | SimpleCNN | 63.91 | -12.49 | -13.96 | 100.00 | 0.0000*** |
| 9 | CT_DCENet | 61.51 | -14.90 | -14.93 | 100.00 | 0.0000*** |

## SSVEP / ssvep_beta (cross_block) — CNNFormer [SSVEP40] | denoiser_aware | native (n=70)
Clean baseline: **28.54%** | Raw noisy: **23.89%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGIFNet | 20.17 | -3.72 | -7.29 | 74.29 | 0.0000*** |
| 2 | EEGDnet | 19.93 | -2.10 | -7.33 | 61.43 | 0.0170* |
| 3 | ResCNN | 15.51 | -4.54 | -9.04 | 80.00 | 0.0000*** |
| 4 | SimpleCNN | 15.00 | -4.64 | -9.86 | 75.71 | 0.0000*** |
| 5 | CT_DCENet | 12.43 | -5.72 | -10.80 | 80.00 | 0.0000*** |

## SSVEP / ssvep_beta (cross_block) — CNNFormer [SSVEP40] | frozen_clean | native (n=70)
Clean baseline: **31.04%** | Raw noisy: **26.31%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 26.43 | +0.12 | +0.21 | 42.86 | 0.2674 |
| 2 | Identity | 26.31 | +0.00 | +0.00 | 0.00 | -- |
| 3 | ASR | 25.06 | -1.26 | +0.11 | 61.43 | 0.0197* |
| 4 | WaveletBayes | 22.65 | -3.67 | -5.79 | 77.14 | 0.0000*** |
| 5 | EEGIFNet | 20.04 | -6.28 | -9.54 | 80.00 | 0.0000*** |
| 6 | EEGDnet | 19.40 | -6.91 | -11.28 | 84.29 | 0.0000*** |
| 7 | ResCNN | 17.28 | -9.03 | -13.27 | 85.71 | 0.0000*** |
| 8 | SimpleCNN | 15.59 | -10.72 | -15.62 | 85.71 | 0.0000*** |
| 9 | CT_DCENet | 11.34 | -14.98 | -21.22 | 87.14 | 0.0000*** |

## SSVEP / ssvep_beta (cross_block) — CNNFormer [SSVEP40] | noise_augmented | native (n=70)
Clean baseline: **25.43%** | Raw noisy: **21.49%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 21.61 | +0.12 | -0.04 | 47.14 | 0.2365 |
| 2 | Identity | 21.49 | +0.00 | +0.00 | 0.00 | -- |
| 3 | ASR | 19.78 | -1.71 | -0.57 | 72.86 | 0.0002*** |
| 4 | WaveletBayes | 18.06 | -3.43 | -4.71 | 75.71 | 0.0000*** |
| 5 | EEGIFNet | 16.45 | -5.04 | -8.02 | 81.43 | 0.0000*** |
| 6 | EEGDnet | 15.85 | -5.64 | -9.38 | 82.86 | 0.0000*** |
| 7 | ResCNN | 14.51 | -6.98 | -10.87 | 84.29 | 0.0000*** |
| 8 | SimpleCNN | 13.01 | -8.48 | -12.38 | 84.29 | 0.0000*** |
| 9 | CT_DCENet | 9.42 | -12.07 | -16.97 | 90.00 | 0.0000*** |

## SSVEP / ssvep_beta (cross_block) — FBCCA [SSVEP40] | frozen_clean | native (n=70)
Clean baseline: **59.75%** | Raw noisy: **57.60%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 57.60 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 57.57 | -0.03 | -0.14 | 47.14 | 0.5824 |
| 3 | ASR | 56.92 | -0.69 | -0.18 | 61.43 | 0.1019 |
| 4 | WaveletBayes | 50.68 | -6.93 | -6.11 | 97.14 | 0.0000*** |
| 5 | EEGDnet | 43.94 | -13.67 | -13.76 | 98.57 | 0.0000*** |
| 6 | EEGIFNet | 41.52 | -16.08 | -15.54 | 100.00 | 0.0000*** |
| 7 | ResCNN | 36.33 | -21.27 | -22.72 | 100.00 | 0.0000*** |
| 8 | SimpleCNN | 36.01 | -21.59 | -22.17 | 100.00 | 0.0000*** |
| 9 | CT_DCENet | 29.96 | -27.64 | -28.59 | 100.00 | 0.0000*** |

## SSVEP / ssvep_beta (cross_block) — SSVEPformer [SSVEP40] | frozen_clean | native (n=70)
Clean baseline: **71.64%** | Raw noisy: **64.43%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ASR | 66.63 | +2.20 | +1.21 | 24.29 | 0.0000*** |
| 2 | Identity | 64.43 | +0.00 | +0.00 | 0.00 | -- |
| 3 | BandpassNotch | 64.26 | -0.17 | -0.32 | 58.57 | 0.0856 |
| 4 | WaveletBayes | 61.83 | -2.60 | -1.86 | 84.29 | 0.0000*** |
| 5 | EEGDnet | 61.49 | -2.94 | -5.26 | 71.43 | 0.0000*** |
| 6 | EEGIFNet | 60.48 | -3.95 | -7.96 | 90.00 | 0.0000*** |
| 7 | ResCNN | 56.69 | -7.74 | -11.87 | 95.71 | 0.0000*** |
| 8 | SimpleCNN | 55.52 | -8.91 | -12.52 | 100.00 | 0.0000*** |
| 9 | CT_DCENet | 50.24 | -14.19 | -16.24 | 100.00 | 0.0000*** |



# MTB-EEG v1.0 16-Model Core-SNR Head-to-Head (-5, 0, +5 dB)

# MTB-EEG Stratified Evaluation Leaderboard

## EMOTION / DEAP (subject_dependent_trial_cv) — DeepConvNet [A] | denoiser_aware | locked_development_alpha (n=20)
Clean baseline: **51.79%** | Raw noisy: **48.38%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 50.85 | +2.47 | +0.51 | 30.00 | 0.0319* |
| 2 | CT_DCENet | 50.33 | +1.72 | +0.04 | 40.00 | 0.3420 |
| 3 | SimpleCNN | 50.12 | +2.28 | -0.02 | 25.00 | 0.0029** |
| 4 | EEGIFNet | 49.05 | +0.87 | -0.50 | 50.00 | 0.3537 |
| 5 | EEGDnet | 48.26 | +1.06 | +1.37 | 35.00 | 0.2127 |
| 6 | WaveletBayes | 46.54 | -0.25 | +1.87 | 60.00 | 0.3537 |

## EMOTION / DEAP (subject_dependent_trial_cv) — DeepConvNet [A] | frozen_clean | locked_development_alpha (n=20)
Clean baseline: **55.48%** | Raw noisy: **49.20%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 53.76 | +4.56 | -0.50 | 10.00 | 0.0003*** |
| 2 | CT_DCENet | 53.45 | +4.25 | -0.79 | 10.00 | 0.0005*** |
| 3 | SimpleCNN | 52.79 | +3.59 | -1.42 | 20.00 | 0.0009*** |
| 4 | BandpassNotch | 52.08 | +2.89 | -0.39 | 15.00 | 0.0020** |
| 5 | EEGIFNet | 51.94 | +2.74 | -1.16 | 15.00 | 0.0019** |
| 6 | Identity | 49.20 | +0.00 | +0.00 | 0.00 | -- |
| 7 | ICA_ICLabel | 48.85 | -0.35 | -6.05 | 55.00 | 1.0000 |
| 8 | EEGDnet | 48.42 | -0.78 | -4.51 | 50.00 | 1.0000 |
| 9 | ASR | 48.27 | -0.93 | -5.13 | 45.00 | 1.0000 |
| 10 | WaveletBayes | 47.29 | -1.91 | -4.67 | 75.00 | 0.1183 |

## EMOTION / DEAP (subject_dependent_trial_cv) — DeepConvNet [A] | noise_augmented | locked_development_alpha (n=20)
Clean baseline: **51.19%** | Raw noisy: **47.77%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CT_DCENet | 51.48 | +3.71 | +0.09 | 15.00 | 0.0043** |
| 2 | ResCNN | 51.29 | +3.52 | +0.22 | 20.00 | 0.0068** |
| 3 | SimpleCNN | 50.84 | +3.07 | -0.27 | 20.00 | 0.0068** |
| 4 | EEGIFNet | 50.43 | +2.67 | +0.20 | 20.00 | 0.0068** |
| 5 | BandpassNotch | 49.90 | +2.13 | +0.19 | 20.00 | 0.0068** |
| 6 | ASR | 48.44 | +0.67 | -2.94 | 60.00 | 1.0000 |
| 7 | ICA_ICLabel | 48.00 | +0.23 | -3.17 | 50.00 | 1.0000 |
| 8 | EEGDnet | 47.80 | +0.04 | -2.32 | 40.00 | 1.0000 |
| 9 | Identity | 47.77 | +0.00 | +0.00 | 0.00 | -- |
| 10 | WaveletBayes | 47.05 | -0.72 | -2.26 | 80.00 | 0.0377* |

## EMOTION / DEAP (subject_dependent_trial_cv) — DeepConvNet [V] | denoiser_aware | locked_development_alpha (n=20)
Clean baseline: **56.03%** | Raw noisy: **51.36%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CT_DCENet | 54.37 | +3.00 | +0.11 | 15.00 | 0.0003*** |
| 2 | ResCNN | 54.20 | +3.47 | -0.40 | 10.00 | 0.0003*** |
| 3 | SimpleCNN | 53.71 | +3.70 | -1.42 | 5.00 | 0.0003*** |
| 4 | EEGIFNet | 53.41 | +1.80 | +0.39 | 20.00 | 0.0592 |
| 5 | EEGDnet | 50.17 | +1.97 | +2.42 | 20.00 | 0.0167* |
| 6 | WaveletBayes | 48.79 | -0.19 | +3.38 | 55.00 | 0.8124 |

## EMOTION / DEAP (subject_dependent_trial_cv) — DeepConvNet [V] | frozen_clean | locked_development_alpha (n=20)
Clean baseline: **58.56%** | Raw noisy: **50.85%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 56.50 | +5.65 | +0.23 | 5.00 | 0.0000*** |
| 2 | CT_DCENet | 55.79 | +4.94 | -0.48 | 10.00 | 0.0001*** |
| 3 | SimpleCNN | 55.05 | +4.20 | -0.68 | 15.00 | 0.0008*** |
| 4 | BandpassNotch | 54.41 | +3.56 | +1.19 | 10.00 | 0.0003*** |
| 5 | EEGIFNet | 54.30 | +3.45 | -0.03 | 10.00 | 0.0008*** |
| 6 | Identity | 50.85 | +0.00 | +0.00 | 0.00 | -- |
| 7 | ICA_ICLabel | 48.28 | -2.57 | -10.22 | 65.00 | 0.2462 |
| 8 | EEGDnet | 48.19 | -2.66 | -4.69 | 60.00 | 0.2462 |
| 9 | WaveletBayes | 47.35 | -3.50 | -3.98 | 70.00 | 0.0483* |
| 10 | ASR | 46.05 | -4.80 | -11.24 | 65.00 | 0.1453 |

## EMOTION / DEAP (subject_dependent_trial_cv) — DeepConvNet [V] | noise_augmented | locked_development_alpha (n=20)
Clean baseline: **54.45%** | Raw noisy: **49.73%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CT_DCENet | 53.80 | +4.06 | -0.54 | 20.00 | 0.0183* |
| 2 | ResCNN | 53.71 | +3.98 | -0.32 | 20.00 | 0.0159* |
| 3 | EEGIFNet | 53.06 | +3.33 | -0.53 | 20.00 | 0.0043** |
| 4 | SimpleCNN | 52.96 | +3.23 | -0.80 | 20.00 | 0.0159* |
| 5 | BandpassNotch | 52.43 | +2.70 | -0.33 | 25.00 | 0.0159* |
| 6 | Identity | 49.73 | +0.00 | +0.00 | 0.00 | -- |
| 7 | EEGDnet | 48.97 | -0.76 | -6.03 | 55.00 | 0.7366 |
| 8 | ICA_ICLabel | 48.44 | -1.29 | -6.04 | 60.00 | 0.7366 |
| 9 | WaveletBayes | 48.26 | -1.47 | -2.07 | 75.00 | 0.0223* |
| 10 | ASR | 46.91 | -2.82 | -8.23 | 75.00 | 0.0983 |

## EMOTION / DEAP (subject_dependent_trial_cv) — TSception [A] | denoiser_aware | locked_development_alpha (n=20)
Clean baseline: **52.30%** | Raw noisy: **46.89%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 51.49 | +4.60 | +0.15 | 20.00 | 0.0099** |
| 2 | CT_DCENet | 51.34 | +3.11 | -1.38 | 15.00 | 0.0099** |
| 3 | SimpleCNN | 50.78 | +3.51 | -0.15 | 15.00 | 0.0016** |
| 4 | EEGIFNet | 49.31 | +1.84 | +0.35 | 40.00 | 0.2087 |
| 5 | EEGDnet | 48.67 | +0.76 | +1.43 | 30.00 | 0.2655 |
| 6 | WaveletBayes | 47.75 | -0.27 | +1.34 | 65.00 | 0.2774 |

## EMOTION / DEAP (subject_dependent_trial_cv) — TSception [A] | frozen_clean | locked_development_alpha (n=20)
Clean baseline: **55.16%** | Raw noisy: **44.50%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 52.33 | +7.82 | -0.10 | 10.00 | 0.0001*** |
| 2 | CT_DCENet | 51.06 | +6.55 | -1.38 | 5.00 | 0.0000*** |
| 3 | EEGIFNet | 51.04 | +6.53 | -0.69 | 10.00 | 0.0001*** |
| 4 | SimpleCNN | 50.81 | +6.30 | -0.75 | 5.00 | 0.0000*** |
| 5 | BandpassNotch | 49.41 | +4.90 | -0.69 | 15.00 | 0.0004*** |
| 6 | EEGDnet | 45.76 | +1.26 | -3.75 | 25.00 | 0.3588 |
| 7 | ASR | 45.09 | +0.59 | -8.68 | 45.00 | 1.0000 |
| 8 | ICA_ICLabel | 44.77 | +0.27 | -8.18 | 45.00 | 1.0000 |
| 9 | Identity | 44.50 | +0.00 | +0.00 | 0.00 | -- |
| 10 | WaveletBayes | 43.68 | -0.83 | -2.32 | 55.00 | 0.3588 |

## EMOTION / DEAP (subject_dependent_trial_cv) — TSception [A] | noise_augmented | locked_development_alpha (n=20)
Clean baseline: **52.06%** | Raw noisy: **48.01%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | SimpleCNN | 51.52 | +3.52 | -0.15 | 15.00 | 0.0077** |
| 2 | ResCNN | 51.34 | +3.33 | -0.13 | 30.00 | 0.0186* |
| 3 | CT_DCENet | 51.28 | +3.28 | -0.12 | 20.00 | 0.0190* |
| 4 | EEGIFNet | 51.07 | +3.06 | -0.49 | 25.00 | 0.0190* |
| 5 | BandpassNotch | 50.62 | +2.62 | +0.01 | 20.00 | 0.0190* |
| 6 | EEGDnet | 49.38 | +1.38 | -1.36 | 25.00 | 0.0958 |
| 7 | Identity | 48.01 | +0.00 | +0.00 | 0.00 | -- |
| 8 | WaveletBayes | 47.64 | -0.37 | -0.36 | 60.00 | 1.0000 |
| 9 | ICA_ICLabel | 47.42 | -0.58 | -4.12 | 55.00 | 1.0000 |
| 10 | ASR | 47.18 | -0.82 | -5.26 | 55.00 | 0.8321 |

## EMOTION / DEAP (subject_dependent_trial_cv) — TSception [V] | denoiser_aware | locked_development_alpha (n=20)
Clean baseline: **58.61%** | Raw noisy: **48.75%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 55.77 | +7.01 | +0.62 | 5.00 | 0.0000*** |
| 2 | CT_DCENet | 54.56 | +5.67 | -0.46 | 10.00 | 0.0001*** |
| 3 | SimpleCNN | 53.67 | +5.57 | -0.68 | 10.00 | 0.0004*** |
| 4 | EEGIFNet | 52.37 | +4.22 | +0.16 | 15.00 | 0.0012** |
| 5 | EEGDnet | 50.63 | +3.22 | +2.96 | 5.00 | 0.0000*** |
| 6 | WaveletBayes | 48.13 | -0.07 | +1.59 | 55.00 | 0.9854 |

## EMOTION / DEAP (subject_dependent_trial_cv) — TSception [V] | frozen_clean | locked_development_alpha (n=20)
Clean baseline: **61.98%** | Raw noisy: **46.45%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 57.15 | +10.70 | -0.45 | 5.00 | 0.0001*** |
| 2 | EEGIFNet | 55.07 | +8.62 | -2.04 | 10.00 | 0.0001*** |
| 3 | CT_DCENet | 54.73 | +8.28 | -2.51 | 10.00 | 0.0002*** |
| 4 | SimpleCNN | 54.41 | +7.96 | -2.63 | 5.00 | 0.0001*** |
| 5 | BandpassNotch | 53.80 | +7.35 | -0.29 | 5.00 | 0.0001*** |
| 6 | EEGDnet | 48.53 | +2.08 | -7.07 | 35.00 | 0.0645 |
| 7 | Identity | 46.45 | +0.00 | +0.00 | 0.00 | -- |
| 8 | ICA_ICLabel | 46.00 | -0.45 | -11.04 | 55.00 | 1.0000 |
| 9 | ASR | 45.96 | -0.49 | -14.38 | 55.00 | 1.0000 |
| 10 | WaveletBayes | 45.23 | -1.22 | -7.12 | 80.00 | 0.0048** |

## EMOTION / DEAP (subject_dependent_trial_cv) — TSception [V] | noise_augmented | locked_development_alpha (n=20)
Clean baseline: **56.81%** | Raw noisy: **48.98%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 55.03 | +6.05 | -0.16 | 10.00 | 0.0004*** |
| 2 | SimpleCNN | 54.17 | +5.20 | -0.76 | 10.00 | 0.0004*** |
| 3 | EEGIFNet | 54.06 | +5.09 | -0.22 | 15.00 | 0.0004*** |
| 4 | BandpassNotch | 53.88 | +4.90 | -1.13 | 15.00 | 0.0002*** |
| 5 | CT_DCENet | 53.27 | +4.29 | -0.71 | 15.00 | 0.0024** |
| 6 | EEGDnet | 50.81 | +1.84 | -4.08 | 25.00 | 0.0428* |
| 7 | Identity | 48.98 | +0.00 | +0.00 | 0.00 | -- |
| 8 | WaveletBayes | 48.08 | -0.90 | -4.41 | 70.00 | 0.7365 |
| 9 | ICA_ICLabel | 47.70 | -1.28 | -9.00 | 55.00 | 0.7365 |
| 10 | ASR | 47.48 | -1.49 | -8.43 | 55.00 | 0.7365 |

## MI / mi_bci (cross_session) — EEGNetRef [MI] | denoiser_aware | native (n=9)
Clean baseline: **46.33%** | Raw noisy: **32.03%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 42.18 | +10.15 | -2.10 | 11.11 | 0.0977 |
| 2 | EEGIFNet | 41.80 | +10.54 | -2.32 | 33.33 | 0.2227 |
| 3 | ResCNN | 39.80 | +8.75 | -4.63 | 22.22 | 0.2227 |
| 4 | SimpleCNN | 37.64 | +7.11 | -2.51 | 44.44 | 0.3008 |
| 5 | CT_DCENet | 37.08 | +6.41 | -3.99 | 33.33 | 0.2188 |

## MI / mi_bci (cross_session) — EEGNetRef [MI] | frozen_clean | native (n=9)
Clean baseline: **49.27%** | Raw noisy: **29.58%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 39.87 | +10.29 | -3.08 | 11.11 | 0.1289 |
| 2 | SimpleCNN | 39.51 | +9.93 | -6.86 | 11.11 | 0.1953 |
| 3 | ResCNN | 39.40 | +9.82 | -6.70 | 11.11 | 0.1094 |
| 4 | CT_DCENet | 39.28 | +9.71 | -8.98 | 11.11 | 0.1953 |
| 5 | EEGIFNet | 39.24 | +9.66 | -5.64 | 22.22 | 0.2344 |
| 6 | ComplexCNN | 39.24 | +9.66 | -7.35 | 11.11 | 0.1953 |
| 7 | DuoCL | 39.00 | +9.42 | -8.47 | 22.22 | 0.1953 |
| 8 | EEGDiR | 37.07 | +7.49 | -7.35 | 11.11 | 0.2344 |
| 9 | ASR | 36.30 | +6.72 | -0.00 | 0.00 | 0.0586 |
| 10 | BandpassNotch | 35.27 | +5.69 | -1.31 | 11.11 | 0.1094 |
| 11 | GCTNet | 34.50 | +4.92 | -14.50 | 22.22 | 0.2344 |
| 12 | FCNN | 33.71 | +4.13 | -13.23 | 22.22 | 0.2344 |
| 13 | NovelCNN | 30.11 | +0.53 | -18.66 | 44.44 | 1.0000 |
| 14 | ICA_ICLabel | 29.99 | +0.41 | -1.12 | 66.67 | 1.0000 |
| 15 | WaveletBayes | 29.97 | +0.40 | -0.50 | 11.11 | 0.1094 |
| 16 | Identity | 29.58 | +0.00 | +0.00 | 0.00 | -- |

## MI / mi_bci (cross_session) — EEGNetRef [MI] | noise_augmented | native (n=9)
Clean baseline: **41.74%** | Raw noisy: **37.77%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ASR | 39.88 | +2.11 | +0.15 | 11.11 | 0.1641 |
| 2 | BandpassNotch | 39.09 | +1.32 | -0.19 | 44.44 | 1.0000 |
| 3 | EEGDnet | 38.56 | +0.79 | -2.65 | 55.56 | 1.0000 |
| 4 | EEGIFNet | 38.05 | +0.28 | -2.89 | 44.44 | 1.0000 |
| 5 | Identity | 37.77 | +0.00 | +0.00 | 0.00 | -- |
| 6 | WaveletBayes | 37.66 | -0.11 | -0.35 | 55.56 | 1.0000 |
| 7 | SimpleCNN | 37.27 | -0.50 | -4.18 | 55.56 | 1.0000 |
| 8 | ComplexCNN | 37.06 | -0.71 | -4.01 | 55.56 | 1.0000 |
| 9 | ResCNN | 36.90 | -0.87 | -4.07 | 55.56 | 1.0000 |
| 10 | EEGDiR | 36.58 | -1.19 | -4.42 | 55.56 | 1.0000 |
| 11 | CT_DCENet | 36.22 | -1.55 | -6.44 | 66.67 | 1.0000 |
| 12 | ICA_ICLabel | 36.06 | -1.71 | -2.78 | 77.78 | 1.0000 |
| 13 | DuoCL | 35.49 | -2.28 | -6.47 | 77.78 | 0.6016 |
| 14 | FCNN | 32.23 | -5.54 | -9.42 | 77.78 | 0.2539 |
| 15 | GCTNet | 31.38 | -6.39 | -10.11 | 77.78 | 0.2539 |
| 16 | NovelCNN | 28.26 | -9.51 | -13.11 | 88.89 | 0.1172 |

## MI / mi_bci (cross_session) — IFNet [MI] | denoiser_aware | native (n=9)
Clean baseline: **71.60%** | Raw noisy: **53.11%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 60.85 | +7.74 | -2.75 | 0.00 | 0.0195* |
| 2 | ResCNN | 60.62 | +7.74 | -4.21 | 0.00 | 0.0195* |
| 3 | EEGIFNet | 60.44 | +7.68 | -2.59 | 0.00 | 0.0195* |
| 4 | SimpleCNN | 59.75 | +6.92 | -4.61 | 0.00 | 0.0195* |
| 5 | CT_DCENet | 57.02 | +4.70 | -6.00 | 11.11 | 0.0195* |

## MI / mi_bci (cross_session) — IFNet [MI] | frozen_clean | native (n=9)
Clean baseline: **76.70%** | Raw noisy: **50.64%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ASR | 60.78 | +10.14 | +0.15 | 0.00 | 0.0586 |
| 2 | EEGDnet | 56.60 | +5.96 | -5.78 | 0.00 | 0.0586 |
| 3 | ResCNN | 56.11 | +5.48 | -4.76 | 11.11 | 0.1172 |
| 4 | EEGIFNet | 55.83 | +5.20 | -6.16 | 11.11 | 0.0938 |
| 5 | SimpleCNN | 55.25 | +4.62 | -6.24 | 11.11 | 0.1914 |
| 6 | ComplexCNN | 55.09 | +4.46 | -5.84 | 11.11 | 0.1914 |
| 7 | GCTNet | 53.16 | +2.53 | -14.29 | 22.22 | 0.4883 |
| 8 | CT_DCENet | 52.90 | +2.26 | -10.65 | 44.44 | 1.0000 |
| 9 | EEGDiR | 52.30 | +1.66 | -9.01 | 22.22 | 0.6562 |
| 10 | BandpassNotch | 51.25 | +0.61 | -0.35 | 11.11 | 0.1758 |
| 11 | Identity | 50.64 | +0.00 | +0.00 | 0.00 | -- |
| 12 | ICA_ICLabel | 50.50 | -0.13 | -2.24 | 55.56 | 1.0000 |
| 13 | WaveletBayes | 50.49 | -0.14 | -0.93 | 55.56 | 1.0000 |
| 14 | DuoCL | 43.94 | -6.69 | -24.07 | 77.78 | 0.1758 |
| 15 | FCNN | 43.79 | -6.84 | -23.28 | 88.89 | 0.0938 |
| 16 | NovelCNN | 35.21 | -15.42 | -39.11 | 100.00 | 0.0586 |

## MI / mi_bci (cross_session) — IFNet [MI] | noise_augmented | native (n=9)
Clean baseline: **70.56%** | Raw noisy: **59.64%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ASR | 65.61 | +5.97 | +0.19 | 0.00 | 0.0586 |
| 2 | EEGDnet | 62.60 | +2.97 | -3.05 | 22.22 | 0.2148 |
| 3 | ResCNN | 62.08 | +2.45 | -3.67 | 22.22 | 1.0000 |
| 4 | SimpleCNN | 61.73 | +2.09 | -4.21 | 33.33 | 1.0000 |
| 5 | EEGIFNet | 61.27 | +1.63 | -5.10 | 33.33 | 1.0000 |
| 6 | ComplexCNN | 61.19 | +1.56 | -3.92 | 33.33 | 1.0000 |
| 7 | BandpassNotch | 60.75 | +1.12 | +0.00 | 11.11 | 0.1016 |
| 8 | Identity | 59.64 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 59.45 | -0.19 | +0.42 | 66.67 | 1.0000 |
| 10 | CT_DCENet | 58.98 | -0.66 | -6.66 | 55.56 | 1.0000 |
| 11 | ICA_ICLabel | 58.64 | -1.00 | -2.62 | 77.78 | 1.0000 |
| 12 | EEGDiR | 58.48 | -1.16 | -6.28 | 44.44 | 1.0000 |
| 13 | GCTNet | 57.52 | -2.12 | -10.36 | 66.67 | 1.0000 |
| 14 | DuoCL | 50.72 | -8.91 | -16.63 | 77.78 | 0.2734 |
| 15 | FCNN | 50.52 | -9.12 | -15.11 | 88.89 | 0.1016 |
| 16 | NovelCNN | 36.81 | -22.83 | -32.32 | 100.00 | 0.0586 |

## MI / mi_bci (zero_cal) — EEGNetRef [MI] | denoiser_aware | native (n=9)
Clean baseline: **42.57%** | Raw noisy: **31.10%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 39.81 | +8.71 | -0.67 | 11.11 | 0.0312* |
| 2 | ResCNN | 39.67 | +8.27 | -1.69 | 33.33 | 0.0820 |
| 3 | EEGIFNet | 39.10 | +7.95 | -1.25 | 22.22 | 0.0820 |
| 4 | CT_DCENet | 38.68 | +7.02 | -2.19 | 22.22 | 0.0820 |
| 5 | SimpleCNN | 38.24 | +7.45 | -1.38 | 0.00 | 0.0195* |

## MI / mi_bci (zero_cal) — EEGNetRef [MI] | frozen_clean | native (n=9)
Clean baseline: **44.87%** | Raw noisy: **28.64%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | SimpleCNN | 35.52 | +6.88 | -5.06 | 0.00 | 0.0586 |
| 2 | ResCNN | 34.98 | +6.33 | -6.01 | 0.00 | 0.0586 |
| 3 | CT_DCENet | 34.88 | +6.23 | -6.27 | 11.11 | 0.0703 |
| 4 | ComplexCNN | 34.78 | +6.14 | -6.08 | 0.00 | 0.0586 |
| 5 | EEGDnet | 34.62 | +5.98 | -5.57 | 0.00 | 0.0586 |
| 6 | GCTNet | 34.31 | +5.67 | -8.51 | 11.11 | 0.2344 |
| 7 | EEGIFNet | 33.49 | +4.85 | -8.23 | 11.11 | 0.1562 |
| 8 | DuoCL | 33.26 | +4.62 | -8.78 | 22.22 | 0.1562 |
| 9 | BandpassNotch | 32.71 | +4.07 | -1.39 | 0.00 | 0.0586 |
| 10 | EEGDiR | 32.29 | +3.64 | -8.32 | 33.33 | 0.3906 |
| 11 | ASR | 31.94 | +3.29 | -0.04 | 0.00 | 0.0586 |
| 12 | FCNN | 31.56 | +2.91 | -8.15 | 22.22 | 0.2734 |
| 13 | NovelCNN | 29.17 | +0.52 | -14.35 | 33.33 | 1.0000 |
| 14 | ICA_ICLabel | 28.72 | +0.08 | -0.68 | 44.44 | 1.0000 |
| 15 | Identity | 28.64 | +0.00 | +0.00 | 0.00 | -- |
| 16 | WaveletBayes | 28.60 | -0.04 | +0.02 | 66.67 | 1.0000 |

## MI / mi_bci (zero_cal) — EEGNetRef [MI] | noise_augmented | native (n=9)
Clean baseline: **39.70%** | Raw noisy: **37.24%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 37.65 | +0.41 | -1.53 | 33.33 | 1.0000 |
| 2 | BandpassNotch | 37.47 | +0.23 | -0.68 | 55.56 | 1.0000 |
| 3 | ASR | 37.32 | +0.09 | -0.50 | 22.22 | 1.0000 |
| 4 | ResCNN | 37.30 | +0.06 | -1.65 | 55.56 | 1.0000 |
| 5 | ICA_ICLabel | 37.29 | +0.05 | -0.77 | 33.33 | 1.0000 |
| 6 | EEGIFNet | 37.28 | +0.04 | -1.94 | 44.44 | 1.0000 |
| 7 | Identity | 37.24 | +0.00 | +0.00 | 0.00 | -- |
| 8 | ComplexCNN | 37.22 | -0.01 | -1.50 | 55.56 | 1.0000 |
| 9 | WaveletBayes | 37.19 | -0.05 | +0.06 | 66.67 | 1.0000 |
| 10 | SimpleCNN | 37.18 | -0.05 | -1.78 | 55.56 | 1.0000 |
| 11 | CT_DCENet | 36.98 | -0.26 | -1.85 | 55.56 | 1.0000 |
| 12 | GCTNet | 36.48 | -0.76 | -2.74 | 55.56 | 1.0000 |
| 13 | EEGDiR | 36.39 | -0.84 | -2.25 | 55.56 | 1.0000 |
| 14 | DuoCL | 35.75 | -1.49 | -2.78 | 66.67 | 1.0000 |
| 15 | FCNN | 34.92 | -2.31 | -2.99 | 77.78 | 1.0000 |
| 16 | NovelCNN | 30.10 | -7.14 | -9.32 | 88.89 | 0.1758 |

## MI / mi_bci (zero_cal) — IFNet [MI] | denoiser_aware | native (n=9)
Clean baseline: **43.83%** | Raw noisy: **38.37%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 42.43 | +4.06 | +0.16 | 11.11 | 0.0312* |
| 2 | EEGDnet | 42.39 | +4.34 | -0.37 | 11.11 | 0.0312* |
| 3 | SimpleCNN | 42.25 | +4.22 | -0.07 | 11.11 | 0.0312* |
| 4 | EEGIFNet | 41.54 | +3.50 | -1.46 | 0.00 | 0.0195* |
| 5 | CT_DCENet | 40.21 | +2.82 | -2.56 | 22.22 | 0.0312* |

## MI / mi_bci (zero_cal) — IFNet [MI] | frozen_clean | native (n=9)
Clean baseline: **45.87%** | Raw noisy: **35.20%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 39.07 | +3.87 | -2.91 | 0.00 | 0.0586 |
| 2 | EEGIFNet | 38.49 | +3.29 | -3.61 | 22.22 | 0.3555 |
| 3 | ASR | 38.44 | +3.24 | -0.33 | 0.00 | 0.0586 |
| 4 | SimpleCNN | 38.39 | +3.19 | -3.68 | 11.11 | 0.3555 |
| 5 | ResCNN | 38.35 | +3.15 | -3.29 | 22.22 | 0.5469 |
| 6 | ComplexCNN | 37.99 | +2.79 | -3.51 | 22.22 | 0.5469 |
| 7 | CT_DCENet | 37.14 | +1.94 | -5.38 | 22.22 | 0.6836 |
| 8 | EEGDiR | 37.12 | +1.92 | -4.34 | 22.22 | 0.7734 |
| 9 | GCTNet | 35.77 | +0.57 | -7.97 | 44.44 | 1.0000 |
| 10 | BandpassNotch | 35.70 | +0.50 | +0.15 | 22.22 | 0.5469 |
| 11 | ICA_ICLabel | 35.67 | +0.47 | -0.75 | 33.33 | 1.0000 |
| 12 | DuoCL | 35.33 | +0.13 | -7.70 | 22.22 | 1.0000 |
| 13 | WaveletBayes | 35.29 | +0.09 | -0.71 | 33.33 | 1.0000 |
| 14 | Identity | 35.20 | +0.00 | +0.00 | 0.00 | -- |
| 15 | FCNN | 33.69 | -1.51 | -8.82 | 55.56 | 1.0000 |
| 16 | NovelCNN | 29.07 | -6.13 | -16.09 | 77.78 | 0.3555 |

## MI / mi_bci (zero_cal) — IFNet [MI] | noise_augmented | native (n=9)
Clean baseline: **43.60%** | Raw noisy: **41.69%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 41.69 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 41.28 | -0.40 | -0.58 | 55.56 | 1.0000 |
| 3 | ASR | 41.22 | -0.47 | -0.69 | 55.56 | 1.0000 |
| 4 | WaveletBayes | 40.86 | -0.83 | -1.18 | 88.89 | 0.1289 |
| 5 | ICA_ICLabel | 40.47 | -1.22 | -1.25 | 55.56 | 1.0000 |
| 6 | EEGDnet | 39.34 | -2.35 | -3.45 | 77.78 | 0.8125 |
| 7 | EEGIFNet | 39.01 | -2.67 | -3.81 | 77.78 | 0.6445 |
| 8 | ResCNN | 38.94 | -2.75 | -3.69 | 77.78 | 0.4453 |
| 9 | ComplexCNN | 38.64 | -3.04 | -3.98 | 88.89 | 0.2734 |
| 10 | SimpleCNN | 38.20 | -3.49 | -4.46 | 88.89 | 0.1289 |
| 11 | EEGDiR | 37.73 | -3.95 | -4.94 | 77.78 | 0.1562 |
| 12 | CT_DCENet | 37.64 | -4.05 | -5.52 | 88.89 | 0.1016 |
| 13 | DuoCL | 37.19 | -4.49 | -5.89 | 88.89 | 0.1016 |
| 14 | GCTNet | 35.50 | -6.19 | -8.18 | 88.89 | 0.1289 |
| 15 | FCNN | 34.11 | -7.58 | -9.01 | 100.00 | 0.0586 |
| 16 | NovelCNN | 29.46 | -12.22 | -14.02 | 100.00 | 0.0586 |

## MI / openbmi_mi (cross_session) — EEGNetRef [MI] | denoiser_aware | native (n=54)
Clean baseline: **55.97%** | Raw noisy: **53.74%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 55.36 | +1.63 | -0.09 | 51.85 | 1.0000 |
| 2 | ResCNN | 55.25 | +1.50 | -1.25 | 55.56 | 1.0000 |
| 3 | EEGIFNet | 54.55 | +1.07 | -1.17 | 51.85 | 1.0000 |
| 4 | SimpleCNN | 54.17 | +0.68 | -0.63 | 51.85 | 1.0000 |
| 5 | CT_DCENet | 53.48 | +0.22 | -1.63 | 51.85 | 1.0000 |

## MI / openbmi_mi (cross_session) — EEGNetRef [MI] | frozen_clean | native (n=54)
Clean baseline: **56.82%** | Raw noisy: **53.75%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 55.63 | +1.88 | -0.46 | 38.89 | 0.0985 |
| 2 | EEGIFNet | 55.57 | +1.82 | -0.92 | 38.89 | 0.3127 |
| 3 | ComplexCNN | 55.19 | +1.44 | -1.05 | 44.44 | 0.7262 |
| 4 | ResCNN | 55.13 | +1.39 | -1.14 | 46.30 | 0.7447 |
| 5 | SimpleCNN | 55.08 | +1.33 | -1.31 | 44.44 | 0.9368 |
| 6 | BandpassNotch | 54.96 | +1.21 | -0.19 | 37.04 | 0.1648 |
| 7 | CT_DCENet | 54.71 | +0.96 | -1.84 | 44.44 | 1.0000 |
| 8 | ASR | 54.68 | +0.94 | +0.17 | 29.63 | 0.0909 |
| 9 | EEGDiR | 54.60 | +0.85 | -1.38 | 44.44 | 1.0000 |
| 10 | DuoCL | 54.30 | +0.56 | -2.04 | 53.70 | 1.0000 |
| 11 | Identity | 53.75 | +0.00 | +0.00 | 0.00 | -- |
| 12 | WaveletBayes | 53.69 | -0.05 | -0.15 | 48.15 | 1.0000 |
| 13 | GCTNet | 53.63 | -0.12 | -3.06 | 61.11 | 1.0000 |
| 14 | ICA_ICLabel | 53.33 | -0.42 | -0.99 | 57.41 | 1.0000 |
| 15 | FCNN | 53.05 | -0.70 | -2.94 | 50.00 | 1.0000 |
| 16 | NovelCNN | 51.89 | -1.86 | -4.56 | 59.26 | 0.3124 |

## MI / openbmi_mi (cross_session) — EEGNetRef [MI] | noise_augmented | native (n=54)
Clean baseline: **54.39%** | Raw noisy: **52.99%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | SimpleCNN | 53.33 | +0.35 | -1.27 | 44.44 | 1.0000 |
| 2 | BandpassNotch | 53.27 | +0.28 | -0.69 | 46.30 | 1.0000 |
| 3 | ResCNN | 53.11 | +0.12 | -1.45 | 51.85 | 1.0000 |
| 4 | EEGIFNet | 53.08 | +0.09 | -1.38 | 50.00 | 1.0000 |
| 5 | EEGDnet | 53.07 | +0.08 | -1.47 | 57.41 | 1.0000 |
| 6 | ComplexCNN | 53.00 | +0.01 | -1.52 | 50.00 | 1.0000 |
| 7 | Identity | 52.99 | +0.00 | +0.00 | 0.00 | -- |
| 8 | WaveletBayes | 52.87 | -0.12 | -0.15 | 51.85 | 1.0000 |
| 9 | EEGDiR | 52.85 | -0.14 | -1.50 | 61.11 | 1.0000 |
| 10 | ASR | 52.76 | -0.22 | -0.42 | 48.15 | 1.0000 |
| 11 | ICA_ICLabel | 52.67 | -0.32 | -1.07 | 57.41 | 1.0000 |
| 12 | CT_DCENet | 52.52 | -0.46 | -2.06 | 50.00 | 1.0000 |
| 13 | DuoCL | 52.33 | -0.66 | -2.05 | 51.85 | 1.0000 |
| 14 | GCTNet | 51.84 | -1.15 | -2.50 | 62.96 | 0.3992 |
| 15 | FCNN | 51.64 | -1.34 | -2.58 | 61.11 | 0.5373 |
| 16 | NovelCNN | 51.11 | -1.88 | -3.13 | 64.81 | 0.5373 |

## MI / openbmi_mi (cross_session) — IFNet [MI] | denoiser_aware | native (n=54)
Clean baseline: **68.99%** | Raw noisy: **65.35%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 67.36 | +2.02 | +0.44 | 27.78 | 0.0002*** |
| 2 | EEGIFNet | 67.00 | +1.51 | -0.31 | 33.33 | 0.0030** |
| 3 | SimpleCNN | 66.97 | +1.29 | -0.46 | 37.04 | 0.0208* |
| 4 | ResCNN | 66.88 | +1.31 | -0.58 | 31.48 | 0.0062** |
| 5 | CT_DCENet | 65.37 | +0.16 | -1.60 | 46.30 | 0.8768 |

## MI / openbmi_mi (cross_session) — IFNet [MI] | frozen_clean | native (n=54)
Clean baseline: **71.01%** | Raw noisy: **66.40%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 68.59 | +2.19 | +0.22 | 20.37 | 0.0000*** |
| 2 | EEGIFNet | 68.22 | +1.83 | -0.73 | 29.63 | 0.0007*** |
| 3 | ResCNN | 68.01 | +1.62 | -0.58 | 25.93 | 0.0009*** |
| 4 | SimpleCNN | 67.85 | +1.46 | -0.60 | 29.63 | 0.0044** |
| 5 | ComplexCNN | 67.70 | +1.30 | -0.77 | 29.63 | 0.0109* |
| 6 | ASR | 67.13 | +0.73 | -0.11 | 42.59 | 0.2938 |
| 7 | CT_DCENet | 66.84 | +0.45 | -1.76 | 38.89 | 1.0000 |
| 8 | BandpassNotch | 66.79 | +0.39 | +0.19 | 22.22 | 0.0009*** |
| 9 | EEGDiR | 66.52 | +0.12 | -1.24 | 57.41 | 1.0000 |
| 10 | Identity | 66.40 | +0.00 | +0.00 | 0.00 | -- |
| 11 | WaveletBayes | 66.31 | -0.09 | +0.36 | 59.26 | 1.0000 |
| 12 | GCTNet | 66.03 | -0.36 | -2.91 | 55.56 | 1.0000 |
| 13 | ICA_ICLabel | 65.41 | -0.98 | -0.97 | 61.11 | 0.0191* |
| 14 | DuoCL | 64.27 | -2.13 | -4.69 | 74.07 | 0.0007*** |
| 15 | FCNN | 62.67 | -3.73 | -5.18 | 83.33 | 0.0000*** |
| 16 | NovelCNN | 55.59 | -10.81 | -14.20 | 94.44 | 0.0000*** |

## MI / openbmi_mi (cross_session) — IFNet [MI] | noise_augmented | native (n=54)
Clean baseline: **69.62%** | Raw noisy: **66.31%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 67.44 | +1.13 | -0.38 | 25.93 | 0.0130* |
| 2 | EEGIFNet | 66.93 | +0.62 | -1.06 | 33.33 | 0.5846 |
| 3 | ASR | 66.84 | +0.52 | +0.07 | 37.04 | 0.5846 |
| 4 | SimpleCNN | 66.81 | +0.50 | -1.10 | 42.59 | 0.5846 |
| 5 | ResCNN | 66.81 | +0.50 | -1.14 | 42.59 | 0.5846 |
| 6 | ComplexCNN | 66.66 | +0.35 | -1.01 | 38.89 | 0.5846 |
| 7 | BandpassNotch | 66.45 | +0.14 | +0.11 | 42.59 | 0.5846 |
| 8 | Identity | 66.31 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 66.06 | -0.25 | +0.11 | 64.81 | 0.2182 |
| 10 | CT_DCENet | 65.73 | -0.58 | -2.22 | 51.85 | 0.5846 |
| 11 | EEGDiR | 65.51 | -0.80 | -1.55 | 62.96 | 0.2481 |
| 12 | ICA_ICLabel | 65.42 | -0.90 | -1.09 | 64.81 | 0.0790 |
| 13 | GCTNet | 64.87 | -1.44 | -3.45 | 66.67 | 0.0130* |
| 14 | DuoCL | 63.72 | -2.59 | -4.50 | 72.22 | 0.0012** |
| 15 | FCNN | 62.24 | -4.07 | -5.13 | 85.19 | 0.0000*** |
| 16 | NovelCNN | 55.00 | -11.31 | -14.12 | 88.89 | 0.0000*** |

## MI / openbmi_mi (zero_cal) — EEGNetRef [MI] | denoiser_aware | native (n=5)
Clean baseline: **69.50%** | Raw noisy: **60.50%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 66.48 | +5.98 | -0.80 | 0.00 | -- |
| 2 | SimpleCNN | 66.23 | +5.39 | -1.24 | 0.00 | -- |
| 3 | EEGDnet | 65.96 | +5.05 | -0.40 | 0.00 | -- |
| 4 | EEGIFNet | 65.84 | +5.19 | -1.36 | 0.00 | -- |
| 5 | CT_DCENet | 65.08 | +4.90 | -2.35 | 0.00 | -- |

## MI / openbmi_mi (zero_cal) — EEGNetRef [MI] | frozen_clean | native (n=5)
Clean baseline: **71.73%** | Raw noisy: **58.16%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ResCNN | 64.90 | +6.74 | -4.12 | 0.00 | -- |
| 2 | SimpleCNN | 64.56 | +6.40 | -4.67 | 0.00 | -- |
| 3 | EEGDnet | 64.55 | +6.38 | -4.05 | 0.00 | -- |
| 4 | ComplexCNN | 64.49 | +6.32 | -4.39 | 0.00 | -- |
| 5 | BandpassNotch | 63.84 | +5.68 | -2.55 | 0.00 | -- |
| 6 | CT_DCENet | 63.53 | +5.36 | -5.27 | 0.00 | -- |
| 7 | GCTNet | 63.35 | +5.19 | -6.77 | 0.00 | -- |
| 8 | DuoCL | 62.89 | +4.73 | -6.39 | 0.00 | -- |
| 9 | EEGIFNet | 62.77 | +4.61 | -5.75 | 0.00 | -- |
| 10 | EEGDiR | 61.61 | +3.45 | -6.54 | 0.00 | -- |
| 11 | ASR | 60.04 | +1.88 | -0.30 | 0.00 | -- |
| 12 | FCNN | 59.99 | +1.83 | -8.38 | 20.00 | -- |
| 13 | ICA_ICLabel | 59.41 | +1.25 | -0.79 | 0.00 | -- |
| 14 | Identity | 58.16 | +0.00 | +0.00 | 0.00 | -- |
| 15 | WaveletBayes | 57.86 | -0.31 | +0.07 | 100.00 | -- |
| 16 | NovelCNN | 54.80 | -3.37 | -15.55 | 100.00 | -- |

## MI / openbmi_mi (zero_cal) — EEGNetRef [MI] | noise_augmented | native (n=5)
Clean baseline: **68.20%** | Raw noisy: **65.42%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 65.64 | +0.22 | -0.35 | 60.00 | -- |
| 2 | BandpassNotch | 65.56 | +0.14 | -0.32 | 40.00 | -- |
| 3 | Identity | 65.42 | +0.00 | +0.00 | 0.00 | -- |
| 4 | WaveletBayes | 65.16 | -0.26 | +0.00 | 100.00 | -- |
| 5 | ResCNN | 65.13 | -0.30 | -1.24 | 60.00 | -- |
| 6 | EEGIFNet | 65.02 | -0.40 | -1.19 | 80.00 | -- |
| 7 | SimpleCNN | 64.87 | -0.56 | -1.31 | 80.00 | -- |
| 8 | ASR | 64.75 | -0.68 | -0.60 | 40.00 | -- |
| 9 | ComplexCNN | 64.68 | -0.74 | -1.46 | 80.00 | -- |
| 10 | CT_DCENet | 64.29 | -1.13 | -1.89 | 100.00 | -- |
| 11 | EEGDiR | 63.91 | -1.51 | -1.85 | 100.00 | -- |
| 12 | ICA_ICLabel | 63.83 | -1.60 | -1.30 | 100.00 | -- |
| 13 | GCTNet | 63.26 | -2.17 | -3.30 | 100.00 | -- |
| 14 | DuoCL | 62.74 | -2.69 | -3.50 | 100.00 | -- |
| 15 | FCNN | 61.06 | -4.36 | -4.33 | 100.00 | -- |
| 16 | NovelCNN | 54.84 | -10.58 | -12.20 | 100.00 | -- |

## MI / openbmi_mi (zero_cal) — IFNet [MI] | denoiser_aware | native (n=5)
Clean baseline: **71.89%** | Raw noisy: **66.99%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 68.96 | +1.97 | -0.19 | 0.00 | -- |
| 2 | EEGIFNet | 68.22 | +1.20 | -1.26 | 0.00 | -- |
| 3 | ResCNN | 68.10 | +1.55 | -0.69 | 0.00 | -- |
| 4 | SimpleCNN | 67.85 | +1.14 | -0.66 | 20.00 | -- |
| 5 | CT_DCENet | 67.35 | +0.48 | -1.70 | 40.00 | -- |

## MI / openbmi_mi (zero_cal) — IFNet [MI] | frozen_clean | native (n=5)
Clean baseline: **73.04%** | Raw noisy: **66.18%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGIFNet | 68.14 | +1.96 | -1.67 | 0.00 | -- |
| 2 | EEGDnet | 68.00 | +1.82 | -1.26 | 0.00 | -- |
| 3 | ResCNN | 67.71 | +1.53 | -1.98 | 0.00 | -- |
| 4 | SimpleCNN | 67.31 | +1.13 | -1.96 | 0.00 | -- |
| 5 | ComplexCNN | 67.14 | +0.96 | -2.04 | 20.00 | -- |
| 6 | CT_DCENet | 66.75 | +0.57 | -3.03 | 20.00 | -- |
| 7 | BandpassNotch | 66.26 | +0.08 | -0.11 | 20.00 | -- |
| 8 | Identity | 66.18 | +0.00 | +0.00 | 0.00 | -- |
| 9 | WaveletBayes | 66.04 | -0.14 | -0.37 | 80.00 | -- |
| 10 | ASR | 65.82 | -0.36 | -0.97 | 20.00 | -- |
| 11 | EEGDiR | 65.75 | -0.43 | -2.68 | 80.00 | -- |
| 12 | GCTNet | 65.32 | -0.86 | -5.21 | 80.00 | -- |
| 13 | ICA_ICLabel | 65.22 | -0.96 | -0.54 | 80.00 | -- |
| 14 | DuoCL | 64.59 | -1.59 | -5.66 | 100.00 | -- |
| 15 | FCNN | 62.10 | -4.08 | -6.95 | 100.00 | -- |
| 16 | NovelCNN | 55.26 | -10.92 | -16.33 | 100.00 | -- |

## MI / openbmi_mi (zero_cal) — IFNet [MI] | noise_augmented | native (n=5)
Clean baseline: **70.47%** | Raw noisy: **67.71%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 67.82 | +0.11 | +0.22 | 40.00 | -- |
| 2 | Identity | 67.71 | +0.00 | +0.00 | 0.00 | -- |
| 3 | WaveletBayes | 67.71 | -0.00 | +0.26 | 60.00 | -- |
| 4 | EEGDnet | 67.67 | -0.04 | -0.02 | 60.00 | -- |
| 5 | ResCNN | 67.41 | -0.30 | -0.49 | 80.00 | -- |
| 6 | EEGIFNet | 67.29 | -0.42 | -0.75 | 80.00 | -- |
| 7 | SimpleCNN | 67.27 | -0.44 | -0.55 | 80.00 | -- |
| 8 | ASR | 67.12 | -0.59 | -0.21 | 60.00 | -- |
| 9 | ComplexCNN | 67.05 | -0.66 | -0.61 | 80.00 | -- |
| 10 | ICA_ICLabel | 66.54 | -1.18 | -0.46 | 80.00 | -- |
| 11 | CT_DCENet | 66.49 | -1.22 | -1.49 | 80.00 | -- |
| 12 | EEGDiR | 65.59 | -2.12 | -1.35 | 100.00 | -- |
| 13 | GCTNet | 65.48 | -2.23 | -3.01 | 80.00 | -- |
| 14 | DuoCL | 64.90 | -2.81 | -3.13 | 80.00 | -- |
| 15 | FCNN | 62.76 | -4.95 | -4.35 | 100.00 | -- |
| 16 | NovelCNN | 55.96 | -11.75 | -13.21 | 100.00 | -- |

## SLEEP / mass_ss3 (subject_wise) — AttnSleep [sleep5] | denoiser_aware | generic (n=31)
Clean baseline: **68.75%** | Raw noisy: **48.14%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 62.26 | +14.12 | -6.67 | 0.00 | 0.0000*** |
| 2 | ResCNN | 60.08 | +12.29 | -6.86 | 0.00 | 0.0000*** |
| 3 | SimpleCNN | 58.34 | +11.04 | -8.02 | 0.00 | 0.0000*** |
| 4 | EEGIFNet | 57.59 | +10.08 | -8.18 | 3.23 | 0.0000*** |
| 5 | CT_DCENet | 56.61 | +8.88 | -8.32 | 3.23 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — AttnSleep [sleep5] | frozen_clean | generic (n=31)
Clean baseline: **68.35%** | Raw noisy: **46.68%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 49.38 | +2.70 | -0.79 | 6.45 | 0.0000*** |
| 2 | Identity | 46.68 | +0.00 | +0.00 | 0.00 | -- |
| 3 | WaveletBayes | 45.22 | -1.46 | -2.10 | 67.74 | 0.0006*** |
| 4 | EEGDnet | 39.27 | -7.41 | -25.19 | 83.87 | 0.0000*** |
| 5 | ResCNN | 33.75 | -12.93 | -31.19 | 100.00 | 0.0000*** |
| 6 | SimpleCNN | 33.24 | -13.44 | -32.47 | 100.00 | 0.0000*** |
| 7 | EEGIFNet | 24.02 | -22.67 | -39.02 | 100.00 | 0.0000*** |
| 8 | CT_DCENet | 21.98 | -24.70 | -42.04 | 100.00 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — AttnSleep [sleep5] | frozen_clean | residual_alpha0.5 (n=31)
Clean baseline: **68.35%** | Raw noisy: **46.68%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 48.78 | +2.10 | -0.28 | 3.23 | 0.0000*** |
| 2 | WaveletBayes | 46.22 | -0.46 | -0.81 | 64.52 | 0.0456* |

## SLEEP / mass_ss3 (subject_wise) — AttnSleep [sleep5] | noise_augmented | generic (n=31)
Clean baseline: **69.32%** | Raw noisy: **62.93%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 62.93 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 62.11 | -0.82 | -0.53 | 58.06 | 0.0759 |
| 3 | WaveletBayes | 59.88 | -3.05 | -3.27 | 90.32 | 0.0000*** |
| 4 | EEGDnet | 44.99 | -17.95 | -22.43 | 100.00 | 0.0000*** |
| 5 | ResCNN | 37.46 | -25.47 | -29.38 | 100.00 | 0.0000*** |
| 6 | SimpleCNN | 36.18 | -26.75 | -30.98 | 100.00 | 0.0000*** |
| 7 | EEGIFNet | 27.92 | -35.01 | -37.47 | 100.00 | 0.0000*** |
| 8 | CT_DCENet | 24.80 | -38.13 | -41.01 | 100.00 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — AttnSleep [sleep5] | noise_augmented | residual_alpha0.5 (n=31)
Clean baseline: **69.32%** | Raw noisy: **62.93%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 62.95 | +0.02 | -0.15 | 45.16 | 0.6496 |
| 2 | WaveletBayes | 62.16 | -0.77 | -1.06 | 61.29 | 0.1212 |

## SLEEP / mass_ss3 (subject_wise) — DeepSleepNet [sleep5] | denoiser_aware | generic (n=31)
Clean baseline: **78.02%** | Raw noisy: **51.00%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 70.92 | +19.92 | -6.97 | 0.00 | 0.0000*** |
| 2 | SimpleCNN | 68.12 | +18.24 | -8.30 | 0.00 | 0.0000*** |
| 3 | EEGIFNet | 68.09 | +18.99 | -8.64 | 0.00 | 0.0000*** |
| 4 | ResCNN | 67.61 | +17.31 | -9.38 | 0.00 | 0.0000*** |
| 5 | CT_DCENet | 65.41 | +17.01 | -13.01 | 0.00 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — DeepSleepNet [sleep5] | frozen_clean | generic (n=31)
Clean baseline: **78.51%** | Raw noisy: **51.64%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 55.48 | +3.83 | -1.13 | 6.45 | 0.0000*** |
| 2 | Identity | 51.64 | +0.00 | +0.00 | 0.00 | -- |
| 3 | WaveletBayes | 50.61 | -1.03 | -2.18 | 83.87 | 0.0002*** |
| 4 | EEGDnet | 41.72 | -9.93 | -33.91 | 100.00 | 0.0000*** |
| 5 | ResCNN | 33.16 | -18.49 | -40.65 | 100.00 | 0.0000*** |
| 6 | SimpleCNN | 32.15 | -19.49 | -42.19 | 100.00 | 0.0000*** |
| 7 | EEGIFNet | 21.24 | -30.40 | -51.82 | 100.00 | 0.0000*** |
| 8 | CT_DCENet | 15.33 | -36.31 | -57.74 | 100.00 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — DeepSleepNet [sleep5] | frozen_clean | residual_alpha0.2 (n=31)
Clean baseline: **78.51%** | Raw noisy: **51.64%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 52.97 | +1.32 | -0.07 | 0.00 | 0.0000*** |
| 2 | WaveletBayes | 51.85 | +0.21 | -0.11 | 35.48 | 0.0124* |

## SLEEP / mass_ss3 (subject_wise) — DeepSleepNet [sleep5] | noise_augmented | generic (n=31)
Clean baseline: **77.69%** | Raw noisy: **68.95%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 68.95 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 67.51 | -1.44 | -0.71 | 67.74 | 0.0029** |
| 3 | WaveletBayes | 65.85 | -3.10 | -1.96 | 90.32 | 0.0000*** |
| 4 | EEGDnet | 42.06 | -26.89 | -33.54 | 100.00 | 0.0000*** |
| 5 | ResCNN | 36.54 | -32.40 | -38.65 | 100.00 | 0.0000*** |
| 6 | SimpleCNN | 35.53 | -33.41 | -40.04 | 100.00 | 0.0000*** |
| 7 | EEGIFNet | 26.14 | -42.80 | -48.38 | 100.00 | 0.0000*** |
| 8 | CT_DCENet | 21.69 | -47.25 | -52.43 | 100.00 | 0.0000*** |

## SLEEP / mass_ss3 (subject_wise) — DeepSleepNet [sleep5] | noise_augmented | residual_alpha0.2 (n=31)
Clean baseline: **77.69%** | Raw noisy: **68.95%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 68.98 | +0.03 | +0.04 | 45.16 | 1.0000 |
| 2 | WaveletBayes | 68.91 | -0.03 | +0.03 | 48.39 | 1.0000 |

## SLEEP / sleepedf78 (cross_night) — AttnSleep [sleep5] | denoiser_aware | generic (n=75)
Clean baseline: **48.53%** | Raw noisy: **38.11%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 41.02 | +2.91 | -5.78 | 18.67 | 0.0000*** |
| 2 | ResCNN | 39.77 | +1.21 | -6.90 | 33.33 | 0.0249* |
| 3 | SimpleCNN | 39.03 | +0.54 | -7.60 | 42.67 | 0.1586 |
| 4 | EEGIFNet | 37.13 | -1.24 | -8.69 | 64.00 | 0.0249* |
| 5 | CT_DCENet | 36.17 | -2.53 | -10.33 | 76.00 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — AttnSleep [sleep5] | frozen_clean | generic (n=75)
Clean baseline: **52.61%** | Raw noisy: **38.33%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 38.33 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 37.73 | -0.30 | -2.33 | 50.67 | 0.4131 |
| 3 | WaveletBayes | 34.50 | -3.54 | -5.27 | 96.00 | 0.0000*** |
| 4 | ResCNN | 25.71 | -12.62 | -24.36 | 98.67 | 0.0000*** |
| 5 | EEGDnet | 25.62 | -12.71 | -24.85 | 97.33 | 0.0000*** |
| 6 | SimpleCNN | 25.61 | -12.72 | -24.79 | 98.67 | 0.0000*** |
| 7 | EEGIFNet | 24.01 | -14.32 | -26.14 | 100.00 | 0.0000*** |
| 8 | CT_DCENet | 20.51 | -17.82 | -30.31 | 100.00 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — AttnSleep [sleep5] | frozen_clean | residual_alpha0.5 (n=75)
Clean baseline: **52.30%** | Raw noisy: **38.04%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 38.25 | +0.21 | -1.15 | 38.67 | 0.0356* |
| 2 | WaveletBayes | 36.34 | -1.70 | -2.47 | 90.67 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — AttnSleep [sleep5] | noise_augmented | generic (n=75)
Clean baseline: **51.46%** | Raw noisy: **42.98%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 42.98 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 41.07 | -1.61 | -1.99 | 81.33 | 0.0000*** |
| 3 | WaveletBayes | 39.46 | -3.22 | -4.21 | 96.00 | 0.0000*** |
| 4 | ResCNN | 28.45 | -14.53 | -20.86 | 100.00 | 0.0000*** |
| 5 | SimpleCNN | 28.34 | -14.65 | -21.21 | 98.67 | 0.0000*** |
| 6 | EEGDnet | 27.87 | -15.12 | -21.56 | 97.33 | 0.0000*** |
| 7 | EEGIFNet | 27.72 | -15.27 | -22.19 | 98.67 | 0.0000*** |
| 8 | CT_DCENet | 23.98 | -19.00 | -25.85 | 100.00 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — AttnSleep [sleep5] | noise_augmented | residual_alpha0.5 (n=75)
Clean baseline: **51.13%** | Raw noisy: **42.68%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 42.05 | -0.63 | -1.08 | 70.67 | 0.0000*** |
| 2 | WaveletBayes | 41.18 | -1.50 | -1.96 | 92.00 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — DeepSleepNet [sleep5] | denoiser_aware | generic (n=75)
Clean baseline: **69.10%** | Raw noisy: **50.70%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 43.65 | -7.05 | -23.85 | 82.67 | 0.0000*** |
| 2 | SimpleCNN | 41.38 | -9.37 | -24.99 | 92.00 | 0.0000*** |
| 3 | ResCNN | 40.77 | -9.74 | -25.61 | 93.33 | 0.0000*** |
| 4 | EEGIFNet | 36.98 | -14.33 | -30.19 | 96.00 | 0.0000*** |
| 5 | CT_DCENet | 33.11 | -17.82 | -32.74 | 98.67 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — DeepSleepNet [sleep5] | frozen_clean | generic (n=75)
Clean baseline: **70.12%** | Raw noisy: **49.92%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 49.92 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 49.37 | -0.16 | -2.17 | 48.00 | 0.9327 |
| 3 | WaveletBayes | 45.71 | -3.83 | -3.80 | 94.67 | 0.0000*** |
| 4 | EEGDnet | 29.31 | -20.62 | -37.58 | 100.00 | 0.0000*** |
| 5 | ResCNN | 29.24 | -20.68 | -36.62 | 100.00 | 0.0000*** |
| 6 | SimpleCNN | 29.11 | -20.81 | -36.96 | 100.00 | 0.0000*** |
| 7 | EEGIFNet | 23.98 | -25.94 | -42.54 | 100.00 | 0.0000*** |
| 8 | CT_DCENet | 21.11 | -28.82 | -46.43 | 100.00 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — DeepSleepNet [sleep5] | frozen_clean | residual_alpha0.2 (n=75)
Clean baseline: **69.71%** | Raw noisy: **49.53%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 50.17 | +0.64 | -0.23 | 26.67 | 0.0000*** |
| 2 | WaveletBayes | 49.18 | -0.35 | -0.26 | 78.67 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — DeepSleepNet [sleep5] | noise_augmented | generic (n=75)
Clean baseline: **70.44%** | Raw noisy: **53.46%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 53.46 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 52.10 | -0.97 | -1.62 | 53.33 | 0.0471* |
| 3 | WaveletBayes | 50.22 | -2.84 | -2.38 | 88.00 | 0.0000*** |
| 4 | SimpleCNN | 30.69 | -22.78 | -35.95 | 100.00 | 0.0000*** |
| 5 | ResCNN | 30.51 | -22.95 | -35.84 | 100.00 | 0.0000*** |
| 6 | EEGDnet | 30.27 | -23.19 | -37.13 | 100.00 | 0.0000*** |
| 7 | EEGIFNet | 26.49 | -26.97 | -41.05 | 100.00 | 0.0000*** |
| 8 | CT_DCENet | 23.22 | -30.25 | -44.87 | 100.00 | 0.0000*** |

## SLEEP / sleepedf78 (cross_night) — DeepSleepNet [sleep5] | noise_augmented | residual_alpha0.2 (n=75)
Clean baseline: **70.06%** | Raw noisy: **53.07%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 53.52 | +0.45 | -0.14 | 34.67 | 0.0001*** |
| 2 | WaveletBayes | 52.86 | -0.21 | -0.07 | 70.67 | 0.0016** |

## SLEEP / sleepedf78 (subject_wise) — AttnSleep [sleep5] | denoiser_aware | generic (n=10)
Clean baseline: **62.10%** | Raw noisy: **47.70%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 56.02 | +8.33 | -5.58 | 0.00 | 0.0098** |
| 2 | SimpleCNN | 52.69 | +4.42 | -10.08 | 10.00 | 0.0117* |
| 3 | ResCNN | 52.63 | +5.09 | -8.13 | 0.00 | 0.0098** |
| 4 | EEGIFNet | 52.53 | +5.06 | -8.30 | 10.00 | 0.0117* |
| 5 | CT_DCENet | 52.03 | +4.68 | -7.69 | 10.00 | 0.0117* |

## SLEEP / sleepedf78 (subject_wise) — AttnSleep [sleep5] | frozen_clean | generic (n=10)
Clean baseline: **62.87%** | Raw noisy: **47.04%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 47.04 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 44.24 | -2.80 | -2.73 | 90.00 | 0.0137* |
| 3 | WaveletBayes | 42.08 | -4.96 | -5.70 | 100.00 | 0.0137* |
| 4 | EEGDnet | 30.94 | -16.10 | -27.07 | 100.00 | 0.0137* |
| 5 | ResCNN | 30.57 | -16.47 | -26.73 | 100.00 | 0.0137* |
| 6 | SimpleCNN | 29.38 | -17.66 | -27.54 | 100.00 | 0.0137* |
| 7 | EEGIFNet | 27.83 | -19.22 | -30.45 | 100.00 | 0.0137* |
| 8 | CT_DCENet | 21.73 | -25.31 | -37.29 | 100.00 | 0.0137* |

## SLEEP / sleepedf78 (subject_wise) — AttnSleep [sleep5] | frozen_clean | residual_alpha0.5 (n=10)
Clean baseline: **62.87%** | Raw noisy: **47.04%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 45.95 | -1.09 | -1.19 | 80.00 | 0.0195* |
| 2 | WaveletBayes | 44.58 | -2.47 | -2.47 | 100.00 | 0.0039** |

## SLEEP / sleepedf78 (subject_wise) — AttnSleep [sleep5] | noise_augmented | generic (n=10)
Clean baseline: **64.94%** | Raw noisy: **58.08%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 58.08 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 53.98 | -4.10 | -2.61 | 100.00 | 0.0137* |
| 3 | WaveletBayes | 53.65 | -4.43 | -4.39 | 100.00 | 0.0137* |
| 4 | EEGDnet | 34.01 | -24.07 | -26.70 | 100.00 | 0.0137* |
| 5 | ResCNN | 32.55 | -25.53 | -27.68 | 100.00 | 0.0137* |
| 6 | SimpleCNN | 31.03 | -27.06 | -28.52 | 100.00 | 0.0137* |
| 7 | EEGIFNet | 30.01 | -28.07 | -31.07 | 100.00 | 0.0137* |
| 8 | CT_DCENet | 21.48 | -36.60 | -38.93 | 100.00 | 0.0137* |

## SLEEP / sleepedf78 (subject_wise) — AttnSleep [sleep5] | noise_augmented | residual_alpha0.5 (n=10)
Clean baseline: **64.94%** | Raw noisy: **58.08%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | WaveletBayes | 56.31 | -1.77 | -1.81 | 80.00 | 0.0195* |
| 2 | BandpassNotch | 56.12 | -1.96 | -1.18 | 80.00 | 0.0195* |

## SLEEP / sleepedf78 (subject_wise) — DeepSleepNet [sleep5] | denoiser_aware | generic (n=10)
Clean baseline: **72.67%** | Raw noisy: **52.31%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 64.01 | +11.70 | -8.74 | 0.00 | 0.0098** |
| 2 | EEGIFNet | 59.03 | +5.45 | -12.58 | 20.00 | 0.0391* |
| 3 | ResCNN | 58.82 | +5.60 | -12.64 | 10.00 | 0.0391* |
| 4 | SimpleCNN | 58.07 | +5.62 | -14.30 | 10.00 | 0.0234* |
| 5 | CT_DCENet | 57.34 | +4.77 | -13.82 | 10.00 | 0.0234* |

## SLEEP / sleepedf78 (subject_wise) — DeepSleepNet [sleep5] | frozen_clean | generic (n=10)
Clean baseline: **73.84%** | Raw noisy: **53.68%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 53.85 | +0.17 | -2.19 | 50.00 | 0.9219 |
| 2 | Identity | 53.68 | +0.00 | +0.00 | 0.00 | -- |
| 3 | WaveletBayes | 50.91 | -2.77 | -1.88 | 100.00 | 0.0137* |
| 4 | EEGDnet | 32.22 | -21.46 | -37.70 | 100.00 | 0.0137* |
| 5 | ResCNN | 32.19 | -21.49 | -37.10 | 100.00 | 0.0137* |
| 6 | SimpleCNN | 31.85 | -21.82 | -37.67 | 100.00 | 0.0137* |
| 7 | EEGIFNet | 25.24 | -28.44 | -44.69 | 100.00 | 0.0137* |
| 8 | CT_DCENet | 22.49 | -31.18 | -48.37 | 100.00 | 0.0137* |

## SLEEP / sleepedf78 (subject_wise) — DeepSleepNet [sleep5] | frozen_clean | residual_alpha0.2 (n=10)
Clean baseline: **73.84%** | Raw noisy: **53.68%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 54.46 | +0.78 | -0.27 | 0.00 | 0.0039** |
| 2 | WaveletBayes | 53.41 | -0.27 | -0.02 | 80.00 | 0.0137* |

## SLEEP / sleepedf78 (subject_wise) — DeepSleepNet [sleep5] | noise_augmented | generic (n=10)
Clean baseline: **73.73%** | Raw noisy: **66.63%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 66.63 | +0.00 | +0.00 | 0.00 | -- |
| 2 | WaveletBayes | 63.19 | -3.43 | -2.70 | 100.00 | 0.0137* |
| 3 | BandpassNotch | 61.35 | -5.27 | -1.63 | 100.00 | 0.0137* |
| 4 | EEGDnet | 33.00 | -33.63 | -37.48 | 100.00 | 0.0137* |
| 5 | ResCNN | 32.16 | -34.47 | -36.80 | 100.00 | 0.0137* |
| 6 | SimpleCNN | 32.00 | -34.63 | -37.37 | 100.00 | 0.0137* |
| 7 | EEGIFNet | 24.53 | -42.09 | -45.52 | 100.00 | 0.0137* |
| 8 | CT_DCENet | 22.70 | -43.93 | -48.16 | 100.00 | 0.0137* |

## SLEEP / sleepedf78 (subject_wise) — DeepSleepNet [sleep5] | noise_augmented | residual_alpha0.2 (n=10)
Clean baseline: **73.73%** | Raw noisy: **66.63%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | WaveletBayes | 66.48 | -0.15 | -0.23 | 50.00 | 0.4316 |
| 2 | BandpassNotch | 66.38 | -0.25 | -0.22 | 70.00 | 0.3867 |

## SSVEP / ssvep_bench (cross_block) — CNNFormer [SSVEP40] | denoiser_aware | native (n=35)
Clean baseline: **56.43%** | Raw noisy: **50.74%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGDnet | 48.62 | -2.12 | -5.75 | 62.86 | 0.0183* |
| 2 | EEGIFNet | 45.97 | -4.89 | -8.18 | 85.71 | 0.0000*** |
| 3 | ResCNN | 44.62 | -8.28 | -12.54 | 91.43 | 0.0000*** |
| 4 | SimpleCNN | 39.76 | -11.23 | -15.64 | 91.43 | 0.0000*** |
| 5 | CT_DCENet | 38.11 | -12.09 | -17.34 | 97.14 | 0.0000*** |

## SSVEP / ssvep_bench (cross_block) — CNNFormer [SSVEP40] | frozen_clean | native (n=35)
Clean baseline: **67.14%** | Raw noisy: **60.04%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 60.19 | +0.15 | -0.07 | 37.14 | 0.2619 |
| 2 | Identity | 60.04 | +0.00 | +0.00 | 0.00 | -- |
| 3 | ASR | 58.40 | -1.64 | -0.71 | 62.86 | 0.2619 |
| 4 | EEGDnet | 55.35 | -4.69 | -9.09 | 74.29 | 0.0005*** |
| 5 | WaveletBayes | 54.36 | -5.68 | -6.36 | 82.86 | 0.0000*** |
| 6 | EEGIFNet | 50.48 | -9.56 | -13.88 | 94.29 | 0.0000*** |
| 7 | ResCNN | 46.86 | -13.18 | -18.62 | 91.43 | 0.0000*** |
| 8 | ComplexCNN | 44.19 | -15.85 | -21.39 | 91.43 | 0.0000*** |
| 9 | SimpleCNN | 43.34 | -16.70 | -22.18 | 91.43 | 0.0000*** |
| 10 | EEGDiR | 42.97 | -17.07 | -21.34 | 94.29 | 0.0000*** |
| 11 | CT_DCENet | 36.92 | -23.12 | -28.91 | 94.29 | 0.0000*** |
| 12 | GCTNet | 27.88 | -32.16 | -38.18 | 94.29 | 0.0000*** |
| 13 | DuoCL | 14.18 | -45.86 | -51.82 | 94.29 | 0.0000*** |
| 14 | FCNN | 12.48 | -47.56 | -53.48 | 94.29 | 0.0000*** |
| 15 | NovelCNN | 4.44 | -55.60 | -62.54 | 94.29 | 0.0000*** |

## SSVEP / ssvep_bench (cross_block) — CNNFormer [SSVEP40] | noise_augmented | native (n=35)
Clean baseline: **63.71%** | Raw noisy: **58.85%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 58.90 | +0.05 | -0.57 | 37.14 | 0.6732 |
| 2 | Identity | 58.85 | +0.00 | +0.00 | 0.00 | -- |
| 3 | ASR | 56.11 | -2.73 | -0.50 | 77.14 | 0.0000*** |
| 4 | WaveletBayes | 53.54 | -5.31 | -5.64 | 91.43 | 0.0000*** |
| 5 | EEGDnet | 52.51 | -6.33 | -8.95 | 94.29 | 0.0000*** |
| 6 | EEGIFNet | 48.51 | -10.33 | -12.82 | 97.14 | 0.0000*** |
| 7 | ResCNN | 45.49 | -13.35 | -16.93 | 97.14 | 0.0000*** |
| 8 | ComplexCNN | 42.48 | -16.37 | -19.46 | 97.14 | 0.0000*** |
| 9 | EEGDiR | 41.52 | -17.32 | -19.77 | 97.14 | 0.0000*** |
| 10 | SimpleCNN | 41.09 | -17.76 | -21.36 | 97.14 | 0.0000*** |
| 11 | CT_DCENet | 36.17 | -22.67 | -26.00 | 97.14 | 0.0000*** |
| 12 | GCTNet | 27.75 | -31.10 | -35.23 | 97.14 | 0.0000*** |
| 13 | DuoCL | 14.35 | -44.49 | -48.16 | 97.14 | 0.0000*** |
| 14 | FCNN | 12.70 | -46.15 | -49.38 | 97.14 | 0.0000*** |
| 15 | NovelCNN | 4.57 | -54.28 | -59.64 | 97.14 | 0.0000*** |

## SSVEP / ssvep_bench (cross_block) — FBCCA [SSVEP40] | frozen_clean | native (n=35)
Clean baseline: **62.50%** | Raw noisy: **60.22%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 60.35 | +0.12 | +0.07 | 54.29 | 0.9591 |
| 2 | Identity | 60.22 | +0.00 | +0.00 | 0.00 | -- |
| 3 | ASR | 59.71 | -0.51 | +0.21 | 57.14 | 0.5255 |
| 4 | WaveletBayes | 51.76 | -8.46 | -8.00 | 91.43 | 0.0000*** |
| 5 | EEGDnet | 46.71 | -13.51 | -15.23 | 94.29 | 0.0000*** |
| 6 | EEGIFNet | 43.66 | -16.56 | -16.07 | 100.00 | 0.0000*** |
| 7 | ResCNN | 38.30 | -21.92 | -22.36 | 100.00 | 0.0000*** |
| 8 | EEGDiR | 37.01 | -23.21 | -22.91 | 100.00 | 0.0000*** |
| 9 | SimpleCNN | 36.70 | -23.52 | -24.09 | 100.00 | 0.0000*** |
| 10 | ComplexCNN | 36.40 | -23.82 | -24.27 | 100.00 | 0.0000*** |
| 11 | CT_DCENet | 30.68 | -29.54 | -30.63 | 100.00 | 0.0000*** |
| 12 | GCTNet | 23.02 | -37.20 | -38.89 | 100.00 | 0.0000*** |
| 13 | DuoCL | 8.99 | -51.23 | -53.59 | 100.00 | 0.0000*** |
| 14 | FCNN | 7.80 | -52.42 | -54.02 | 100.00 | 0.0000*** |
| 15 | NovelCNN | 3.87 | -56.35 | -58.80 | 100.00 | 0.0000*** |

## SSVEP / ssvep_bench (cross_block) — SSVEPformer [SSVEP40] | frozen_clean | native (n=35)
Clean baseline: **81.07%** | Raw noisy: **77.74%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 77.79 | +0.05 | +0.00 | 42.86 | 1.0000 |
| 2 | Identity | 77.74 | +0.00 | +0.00 | 0.00 | -- |
| 3 | ASR | 77.52 | -0.21 | +0.07 | 57.14 | 1.0000 |
| 4 | WaveletBayes | 74.30 | -3.44 | -3.79 | 85.71 | 0.0000*** |
| 5 | EEGDnet | 74.20 | -3.54 | -4.45 | 80.00 | 0.0002*** |
| 6 | EEGIFNet | 71.52 | -6.22 | -6.16 | 100.00 | 0.0000*** |
| 7 | ResCNN | 68.83 | -8.91 | -9.59 | 100.00 | 0.0000*** |
| 8 | ComplexCNN | 67.23 | -10.51 | -10.93 | 100.00 | 0.0000*** |
| 9 | EEGDiR | 66.38 | -11.36 | -10.23 | 100.00 | 0.0000*** |
| 10 | SimpleCNN | 64.54 | -13.20 | -13.96 | 100.00 | 0.0000*** |
| 11 | CT_DCENet | 62.46 | -15.28 | -14.93 | 100.00 | 0.0000*** |
| 12 | GCTNet | 55.23 | -22.51 | -23.64 | 100.00 | 0.0000*** |
| 13 | FCNN | 34.74 | -42.99 | -42.02 | 100.00 | 0.0000*** |
| 14 | DuoCL | 33.28 | -44.46 | -45.04 | 100.00 | 0.0000*** |
| 15 | NovelCNN | 11.08 | -66.66 | -69.05 | 100.00 | 0.0000*** |

## SSVEP / ssvep_beta (cross_block) — CNNFormer [SSVEP40] | denoiser_aware | native (n=70)
Clean baseline: **28.54%** | Raw noisy: **25.19%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | EEGIFNet | 20.33 | -4.85 | -7.29 | 77.14 | 0.0000*** |
| 2 | EEGDnet | 20.07 | -3.22 | -7.33 | 65.71 | 0.0005*** |
| 3 | ResCNN | 15.57 | -5.75 | -9.04 | 77.14 | 0.0000*** |
| 4 | SimpleCNN | 14.84 | -6.02 | -9.86 | 75.71 | 0.0000*** |
| 5 | CT_DCENet | 12.23 | -6.99 | -10.80 | 78.57 | 0.0000*** |

## SSVEP / ssvep_beta (cross_block) — CNNFormer [SSVEP40] | frozen_clean | native (n=70)
Clean baseline: **31.04%** | Raw noisy: **27.63%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 27.73 | +0.10 | +0.21 | 44.29 | 0.3350 |
| 2 | Identity | 27.63 | +0.00 | +0.00 | 0.00 | -- |
| 3 | ASR | 26.02 | -1.61 | +0.11 | 62.86 | 0.0005*** |
| 4 | WaveletBayes | 23.51 | -4.12 | -5.79 | 82.86 | 0.0000*** |
| 5 | EEGIFNet | 20.36 | -7.27 | -9.54 | 84.29 | 0.0000*** |
| 6 | EEGDnet | 19.55 | -8.08 | -11.28 | 85.71 | 0.0000*** |
| 7 | ResCNN | 17.38 | -10.24 | -13.27 | 88.57 | 0.0000*** |
| 8 | EEGDiR | 16.25 | -11.37 | -14.15 | 90.00 | 0.0000*** |
| 9 | ComplexCNN | 16.07 | -11.55 | -14.78 | 90.00 | 0.0000*** |
| 10 | SimpleCNN | 15.51 | -12.12 | -15.62 | 90.00 | 0.0000*** |
| 11 | CT_DCENet | 10.96 | -16.67 | -21.22 | 87.14 | 0.0000*** |
| 12 | GCTNet | 9.26 | -18.36 | -21.68 | 90.00 | 0.0000*** |
| 13 | DuoCL | 6.36 | -21.27 | -25.13 | 87.14 | 0.0000*** |
| 14 | FCNN | 4.67 | -22.96 | -26.01 | 88.57 | 0.0000*** |
| 15 | NovelCNN | 2.95 | -24.68 | -28.07 | 91.43 | 0.0000*** |

## SSVEP / ssvep_beta (cross_block) — CNNFormer [SSVEP40] | noise_augmented | native (n=70)
Clean baseline: **25.43%** | Raw noisy: **22.53%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BandpassNotch | 22.60 | +0.07 | -0.04 | 42.86 | 0.3770 |
| 2 | Identity | 22.53 | +0.00 | +0.00 | 0.00 | -- |
| 3 | ASR | 20.72 | -1.81 | -0.57 | 72.86 | 0.0000*** |
| 4 | WaveletBayes | 18.82 | -3.71 | -4.71 | 75.71 | 0.0000*** |
| 5 | EEGIFNet | 16.75 | -5.78 | -8.02 | 82.86 | 0.0000*** |
| 6 | EEGDnet | 15.92 | -6.61 | -9.38 | 87.14 | 0.0000*** |
| 7 | ResCNN | 14.49 | -8.04 | -10.87 | 87.14 | 0.0000*** |
| 8 | EEGDiR | 13.53 | -8.99 | -11.31 | 91.43 | 0.0000*** |
| 9 | ComplexCNN | 13.31 | -9.22 | -11.96 | 87.14 | 0.0000*** |
| 10 | SimpleCNN | 12.99 | -9.54 | -12.38 | 87.14 | 0.0000*** |
| 11 | CT_DCENet | 9.10 | -13.43 | -16.97 | 90.00 | 0.0000*** |
| 12 | GCTNet | 7.90 | -14.62 | -17.52 | 87.14 | 0.0000*** |
| 13 | DuoCL | 5.74 | -16.79 | -19.71 | 87.14 | 0.0000*** |
| 14 | FCNN | 4.61 | -17.92 | -20.64 | 87.14 | 0.0000*** |
| 15 | NovelCNN | 2.76 | -19.77 | -22.50 | 90.00 | 0.0000*** |

## SSVEP / ssvep_beta (cross_block) — FBCCA [SSVEP40] | frozen_clean | native (n=70)
Clean baseline: **59.75%** | Raw noisy: **57.85%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Identity | 57.85 | +0.00 | +0.00 | 0.00 | -- |
| 2 | BandpassNotch | 57.77 | -0.08 | -0.14 | 50.00 | 0.6215 |
| 3 | ASR | 57.21 | -0.64 | -0.18 | 55.71 | 0.0862 |
| 4 | WaveletBayes | 51.16 | -6.68 | -6.11 | 94.29 | 0.0000*** |
| 5 | EEGDnet | 44.22 | -13.62 | -13.76 | 98.57 | 0.0000*** |
| 6 | EEGIFNet | 41.92 | -15.93 | -15.54 | 100.00 | 0.0000*** |
| 7 | EEGDiR | 36.71 | -21.14 | -20.94 | 100.00 | 0.0000*** |
| 8 | ResCNN | 36.42 | -21.43 | -22.72 | 100.00 | 0.0000*** |
| 9 | SimpleCNN | 36.25 | -21.60 | -22.17 | 100.00 | 0.0000*** |
| 10 | ComplexCNN | 34.46 | -23.39 | -24.78 | 100.00 | 0.0000*** |
| 11 | CT_DCENet | 30.07 | -27.78 | -28.59 | 100.00 | 0.0000*** |
| 12 | GCTNet | 22.47 | -35.38 | -36.39 | 100.00 | 0.0000*** |
| 13 | DuoCL | 8.07 | -49.78 | -51.46 | 100.00 | 0.0000*** |
| 14 | FCNN | 7.49 | -50.36 | -51.98 | 100.00 | 0.0000*** |
| 15 | NovelCNN | 3.35 | -54.50 | -56.01 | 100.00 | 0.0000*** |

## SSVEP / ssvep_beta (cross_block) — SSVEPformer [SSVEP40] | frozen_clean | native (n=70)
Clean baseline: **71.64%** | Raw noisy: **66.13%**

| Rank | Model | System Score (%) | Plugin Gain (pp) | Clean Preservation (pp) | Neg. Units (%) | Holm q |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ASR | 67.79 | +1.65 | +1.21 | 25.71 | 0.0001*** |
| 2 | Identity | 66.13 | +0.00 | +0.00 | 0.00 | -- |
| 3 | BandpassNotch | 65.95 | -0.18 | -0.32 | 51.43 | 0.1051 |
| 4 | WaveletBayes | 63.65 | -2.48 | -1.86 | 75.71 | 0.0000*** |
| 5 | EEGDnet | 62.71 | -3.42 | -5.26 | 75.71 | 0.0000*** |
| 6 | EEGIFNet | 61.23 | -4.90 | -7.96 | 94.29 | 0.0000*** |
| 7 | ResCNN | 57.55 | -8.58 | -11.87 | 97.14 | 0.0000*** |
| 8 | SimpleCNN | 56.45 | -9.68 | -12.52 | 100.00 | 0.0000*** |
| 9 | ComplexCNN | 56.05 | -10.08 | -13.16 | 100.00 | 0.0000*** |
| 10 | EEGDiR | 55.72 | -10.41 | -11.86 | 98.57 | 0.0000*** |
| 11 | CT_DCENet | 51.21 | -14.92 | -16.24 | 100.00 | 0.0000*** |
| 12 | GCTNet | 44.53 | -21.60 | -24.96 | 100.00 | 0.0000*** |
| 13 | FCNN | 26.84 | -39.29 | -40.54 | 100.00 | 0.0000*** |
| 14 | DuoCL | 24.46 | -41.67 | -44.98 | 100.00 | 0.0000*** |
| 15 | NovelCNN | 9.29 | -56.84 | -61.28 | 100.00 | 0.0000*** |
