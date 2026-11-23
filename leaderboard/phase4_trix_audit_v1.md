# MTB-EEG Phase 4: TriX-EEG Removal Faithfulness, Black-Box BAC & Cross-Task Proxy Audit

## 1. Spearman Rank Correlation (Signal / TriX Proxies vs. Actual Downstream Plugin Gain)

| Scenario | CC | ΔSNR | TriX DS | TriX FS | U_CNL | Task-Band CNL | Clean Identity | BAC (Corr.) | BAC (Eq.31) | N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MI_EOG_P1 (TriX Rep.) | +0.700 | +0.643 | +0.714 | +0.768 | +0.604 | +0.446 | +0.514 | +0.654 | +0.109 | 15 |
| MI_EMG_P1 | +0.807 | +0.757 | +0.768 | +0.861 | +0.704 | +0.721 | +0.711 | +0.582 | +0.354 | 15 |
| MI_All4_P1 | +0.814 | +0.782 | +0.807 | +0.739 | +0.518 | +0.561 | +0.554 | +0.527 | +0.227 | 15 |
| MI_All4_P2 (NoiseAug) | +0.975 | +0.989 | +0.982 | +0.786 | +0.857 | +0.886 | +0.879 | +0.545 | +0.609 | 15 |
| MI_All4_P3 (DenAware) | +0.800 | +0.800 | +0.900 | +0.800 | +0.900 | +0.900 | +0.500 | +0.600 | +0.800 | 5 |
| MI_Composite_P1 | +0.732 | +0.714 | +0.666 | +0.728 | +0.226 | -0.288 | — | — | — | 14 |
| Emotion_DEAP_P1 | +0.929 | +0.929 | +1.000 | +0.976 | +0.476 | +0.595 | +0.786 | +0.976 | -0.500 | 8 |
| Emotion_DEAP_P2 (NoiseAug) | +0.952 | +0.905 | +0.976 | +0.952 | +0.548 | +0.619 | +0.833 | +0.952 | -0.476 | 8 |
| Emotion_DEAP_P3 (DenAware) | +0.714 | +0.943 | +0.943 | +1.000 | +0.714 | +0.886 | +0.886 | +1.000 | -0.371 | 6 |
| Emotion_Composite_P1 | +0.401 | +0.467 | +0.494 | +0.418 | +0.566 | +0.632 | — | — | — | 13 |
| Sleep_MASS_P1 (Gen.) | +0.952 | +0.952 | +0.976 | +0.167 | +0.905 | +0.929 | +0.881 | -0.524 | +0.881 | 8 |
| Sleep_EDF_P1 (Gen.) | +0.952 | +0.952 | +0.976 | +0.024 | +0.976 | +0.976 | +0.857 | -0.619 | +0.905 | 8 |
| SSVEP_FBCCA_P1 | +0.620 | +0.616 | +0.589 | +0.274 | +0.794 | +0.938 | +0.816 | -0.140 | -0.287 | 18 |
| SSVEP_Deep_P1 | +0.688 | +0.674 | +0.663 | +0.449 | +0.754 | +0.926 | +0.773 | +0.280 | -0.482 | 18 |

## 2. Removal Faithfulness (AGE / CNL / Clean Norm Leakage) — v1.0 Oracle vs. Phase-3 Blind DenoFlow

| Dataset | Model | DS | FS | AGE ↓ | CNL ↓ | Clean Norm Leak ↓ | BAC ↑ | BAC_Eq31 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mi_bci | ASR | 0.497 | 0.493 | 2.037 | 0.123 | 0.027 | 0.558 | 0.537 |
| mi_bci | BandpassNotch | 0.529 | 0.583 | 0.586 | 0.046 | 0.155 | 0.631 | 0.512 |
| mi_bci | EEGDnet | 0.529 | 0.605 | 0.478 | 0.299 | 0.423 | 0.651 | 0.445 |
| mi_bci | ResCNN | 0.451 | 0.559 | 0.521 | 0.393 | 0.600 | 0.615 | 0.410 |
| mi_bci | CT_DCENet | 0.400 | 0.534 | 0.407 | 0.495 | 0.657 | 0.617 | 0.408 |
| mi_bci | DenoFlow_MC_ComplexSpec | 0.707 | 0.745 | 0.332 | 0.090 | 0.192 | 0.666 | 0.481 |
| ssvep_bench_inband | ASR | 0.541 | 0.609 | 1.744 | 0.192 | 0.056 | 0.505 | 0.554 |
| ssvep_bench_inband | EEGDnet | 0.398 | 0.529 | 0.464 | 0.346 | 0.448 | 0.662 | 0.446 |
| ssvep_bench_inband | CT_DCENet | 0.353 | 0.526 | 0.385 | 0.400 | 0.565 | 0.629 | 0.413 |
| ssvep_bench_inband | V1_SingleCh_PB_MSE | 0.498 | 0.587 | 0.405 | 0.322 | 0.332 | 0.622 | 0.351 |
| ssvep_bench_inband | V3_DenoFlow_MC_ComplexSpec | 0.749 | 0.821 | 0.198 | 0.104 | 0.091 | 0.646 | 0.357 |
| ssvep_bench_inband | V4_DenoFlow_MC_CLS | 0.745 | 0.814 | 0.225 | 0.104 | 0.088 | 0.647 | 0.357 |
| sleep_mass_ss3 | BandpassNotch | 0.371 | 0.394 | 0.805 | 0.078 | 0.243 | 0.557 | 0.622 |
| sleep_mass_ss3 | EEGDnet | 0.347 | 0.506 | 0.173 | 0.608 | 0.736 | 0.715 | 0.502 |
| sleep_mass_ss3 | EEGDnet_res0.5 | 0.603 | 0.730 | 0.086 | 0.304 | 0.368 | — | — |
| sleep_mass_ss3 | ResCNN | 0.313 | 0.494 | 0.124 | 0.645 | 0.793 | 0.693 | 0.471 |
| sleep_mass_ss3 | DenoFlow_1D_ComplexSpec | 0.492 | 0.573 | 0.405 | 0.278 | 0.320 | 0.635 | 0.585 |
| emotion_deap | BandpassNotch | 0.541 | 0.656 | 0.361 | 0.084 | 0.166 | 0.638 | 0.389 |
| emotion_deap | ASR | 0.324 | 0.497 | 0.535 | 0.444 | 0.446 | 0.584 | 0.443 |
| emotion_deap | EEGDnet | 0.487 | 0.613 | 0.292 | 0.307 | 0.377 | 0.627 | 0.384 |
| emotion_deap | ResCNN | 0.673 | 0.768 | 0.215 | 0.105 | 0.072 | 0.715 | 0.386 |
| emotion_deap | CT_DCENet | 0.626 | 0.706 | 0.152 | 0.207 | 0.220 | 0.678 | 0.389 |
