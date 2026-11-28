# MTB-EEG Phase 7 Unified Dual-Track 4-Task Benchmark Summary


## ablation_ft_mse_pc | MI (`mi_bci/cross_session`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGIFNet | 1D-Hybrid | 9 | +6.82 | +4.11 | +9.54 | -0.48 | +8.92 | 0.890 | 3.7 |
| ResCNN | 1D-CNN | 9 | +6.28 | +3.60 | +8.96 | -1.23 | +8.52 | 0.887 | 5.8 |
| GCTNet | 1D-Hybrid | 9 | +6.00 | +2.52 | +9.29 | -2.10 | +9.21 | 0.880 | 9.7 |
| EEGDnet | 1D-Transformer | 9 | +5.60 | +2.54 | +8.58 | -1.76 | +8.08 | 0.868 | 3.9 |
| CT_DCENet | 1D-Hybrid | 9 | +3.51 | +1.52 | +5.36 | -5.17 | +6.41 | 0.880 | 20.0 |

## ablation_ft_mse_pc | SSVEP (`ssvep_ssvep_bench/broadband`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 35 | -2.78 | -3.59 | -1.99 | -3.55 | -0.53 | — | 1.7 |
| EEGIFNet | 1D-Hybrid | 35 | -4.11 | -5.72 | -2.76 | -5.55 | -1.87 | — | 1.7 |
| ResCNN | 1D-CNN | 35 | -4.17 | -5.58 | -2.98 | -5.24 | -1.87 | — | 2.5 |
| CT_DCENet | 1D-Hybrid | 35 | -6.95 | -8.56 | -5.48 | -7.98 | -4.71 | — | 13.4 |
| GCTNet | 1D-Hybrid | 35 | -7.04 | -8.87 | -5.38 | -8.52 | -4.52 | — | 5.2 |

## ablation_ft_mse_pc | SSVEP (`ssvep_ssvep_bench/broadband_deep`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 35 | -1.47 | -2.32 | -0.60 | -2.21 | +1.90 | — | 1.7 |
| ResCNN | 1D-CNN | 35 | -2.76 | -4.30 | -1.45 | -5.04 | +0.23 | — | 2.5 |
| EEGIFNet | 1D-Hybrid | 35 | -3.20 | -5.17 | -1.53 | -5.64 | +0.10 | — | 1.7 |
| GCTNet | 1D-Hybrid | 35 | -6.02 | -8.32 | -4.00 | -8.71 | -2.56 | — | 5.2 |
| CT_DCENet | 1D-Hybrid | 35 | -7.31 | -9.48 | -5.28 | -9.46 | -4.21 | — | 13.4 |

## ablation_ft_mse_pc | SSVEP (`ssvep_ssvep_bench/inband_8_80`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 35 | -0.50 | -1.32 | +0.30 | -3.55 | -0.53 | 0.746 | 1.7 |
| EEGIFNet | 1D-Hybrid | 35 | -2.04 | -3.32 | -0.90 | -5.55 | -1.87 | 0.794 | 1.7 |
| ResCNN | 1D-CNN | 35 | -2.28 | -3.29 | -1.39 | -5.24 | -1.87 | 0.792 | 2.5 |
| GCTNet | 1D-Hybrid | 35 | -4.45 | -5.84 | -3.13 | -8.52 | -4.52 | 0.772 | 5.2 |
| CT_DCENet | 1D-Hybrid | 35 | -4.50 | -5.73 | -3.32 | -7.98 | -4.71 | 0.786 | 13.4 |

## ablation_ft_mse_pc | SSVEP (`ssvep_ssvep_bench/inband_8_80_deep`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 35 | +2.49 | +1.63 | +3.40 | -2.21 | +1.90 | 0.746 | 1.7 |
| EEGIFNet | 1D-Hybrid | 35 | +0.66 | -0.65 | +1.90 | -5.64 | +0.10 | 0.794 | 1.7 |
| ResCNN | 1D-CNN | 35 | +0.60 | -0.32 | +1.49 | -5.04 | +0.23 | 0.792 | 2.5 |
| GCTNet | 1D-Hybrid | 35 | -1.61 | -3.00 | -0.21 | -8.71 | -2.56 | 0.772 | 5.2 |
| CT_DCENet | 1D-Hybrid | 35 | -3.01 | -4.54 | -1.48 | -9.46 | -4.21 | 0.786 | 13.4 |

## ablation_ft_mse_pc | Sleep (`sleep_sleepedf2mass`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GCTNet | 1D-Hybrid | 5 | +14.33 | +10.62 | +20.13 | -4.65 | +5.99 | 0.816 | 3.5 |
| ResCNN | 1D-CNN | 5 | +12.21 | +8.30 | +17.87 | -4.61 | +3.79 | 0.813 | 1.8 |
| CT_DCENet | 1D-Hybrid | 5 | +11.27 | +7.70 | +16.35 | -6.13 | -1.00 | 0.804 | 8.1 |
| EEGIFNet | 1D-Hybrid | 5 | +10.95 | +7.20 | +16.45 | -5.24 | +3.02 | 0.811 | 1.2 |
| EEGDnet | 1D-Transformer | 5 | +4.45 | +0.82 | +8.81 | -9.86 | -4.66 | 0.798 | 1.2 |

## ablation_ft_spec_trms | MI (`mi_bci/cross_session`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGIFNet | 1D-Hybrid | 9 | +6.56 | +3.64 | +9.44 | -1.43 | +9.52 | 0.889 | 2.9 |
| ResCNN | 1D-CNN | 9 | +6.39 | +3.51 | +9.24 | -2.04 | +9.98 | 0.887 | 4.1 |
| GCTNet | 1D-Hybrid | 9 | +6.07 | +2.38 | +9.42 | -2.58 | +9.59 | 0.883 | 8.5 |
| EEGDnet | 1D-Transformer | 9 | +4.67 | +1.82 | +7.38 | -2.85 | +8.56 | 0.866 | 3.6 |
| CT_DCENet | 1D-Hybrid | 9 | -1.15 | -2.35 | +0.26 | -11.23 | +4.40 | 0.881 | 18.8 |

## ablation_ft_spec_trms | SSVEP (`ssvep_ssvep_bench/broadband`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 35 | -4.28 | -5.46 | -3.20 | -5.19 | -2.11 | — | 1.6 |
| ResCNN | 1D-CNN | 35 | -7.89 | -9.96 | -6.13 | -9.52 | -5.10 | — | 2.4 |
| GCTNet | 1D-Hybrid | 35 | -9.56 | -11.93 | -7.43 | -9.79 | -7.04 | — | 5.1 |
| EEGIFNet | 1D-Hybrid | 35 | -10.12 | -12.78 | -7.77 | -10.98 | -8.22 | — | 1.6 |
| CT_DCENet | 1D-Hybrid | 35 | -14.11 | -16.98 | -11.65 | -18.12 | -10.94 | — | 12.8 |

## ablation_ft_spec_trms | SSVEP (`ssvep_ssvep_bench/broadband_deep`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 35 | -2.85 | -4.28 | -1.58 | -3.96 | +0.60 | — | 1.6 |
| ResCNN | 1D-CNN | 35 | -6.60 | -8.94 | -4.59 | -9.39 | -2.67 | — | 2.4 |
| GCTNet | 1D-Hybrid | 35 | -8.72 | -11.41 | -6.26 | -9.89 | -4.70 | — | 5.1 |
| EEGIFNet | 1D-Hybrid | 35 | -8.86 | -11.60 | -6.38 | -11.07 | -5.02 | — | 1.6 |
| CT_DCENet | 1D-Hybrid | 35 | -17.25 | -21.22 | -13.76 | -23.96 | -12.50 | — | 12.8 |

## ablation_ft_spec_trms | SSVEP (`ssvep_ssvep_bench/inband_8_80`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 35 | -1.90 | -2.95 | -0.89 | -5.19 | -2.11 | 0.744 | 1.6 |
| ResCNN | 1D-CNN | 35 | -5.13 | -6.61 | -3.79 | -9.52 | -5.10 | 0.779 | 2.4 |
| GCTNet | 1D-Hybrid | 35 | -7.24 | -9.18 | -5.40 | -9.79 | -7.04 | 0.757 | 5.1 |
| EEGIFNet | 1D-Hybrid | 35 | -7.78 | -9.87 | -5.87 | -10.98 | -8.22 | 0.772 | 1.6 |
| CT_DCENet | 1D-Hybrid | 35 | -8.56 | -10.19 | -7.01 | -18.12 | -10.94 | 0.777 | 12.8 |

## ablation_ft_spec_trms | SSVEP (`ssvep_ssvep_bench/inband_8_80_deep`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 35 | +1.33 | +0.25 | +2.42 | -3.96 | +0.60 | 0.744 | 1.6 |
| ResCNN | 1D-CNN | 35 | -2.01 | -3.39 | -0.71 | -9.39 | -2.67 | 0.779 | 2.4 |
| GCTNet | 1D-Hybrid | 35 | -4.00 | -5.92 | -2.12 | -9.89 | -4.70 | 0.757 | 5.1 |
| EEGIFNet | 1D-Hybrid | 35 | -4.33 | -6.32 | -2.40 | -11.07 | -5.02 | 0.772 | 1.6 |
| CT_DCENet | 1D-Hybrid | 35 | -8.18 | -10.14 | -6.33 | -23.96 | -12.50 | 0.777 | 12.8 |

## ablation_zs_raw | MI (`mi_bci/cross_session`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 9 | +6.19 | +2.83 | +9.58 | -2.45 | +4.75 | 0.875 | 1.3 |
| ResCNN | 1D-CNN | 9 | +5.41 | +2.24 | +8.69 | -5.73 | -1.99 | 0.790 | 2.5 |
| EEGIFNet | 1D-Hybrid | 9 | +5.08 | +1.88 | +8.45 | -4.57 | +1.53 | 0.824 | 1.5 |
| CT_DCENet | 1D-Hybrid | 9 | +2.72 | -0.47 | +6.16 | -7.79 | +2.94 | 0.770 | 17.2 |
| GCTNet | 1D-Hybrid | 9 | -1.53 | -3.89 | +0.78 | -8.91 | -3.07 | 0.695 | 6.7 |

## ablation_zs_raw | SSVEP (`ssvep_ssvep_bench/broadband`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 35 | -7.23 | -8.73 | -5.83 | -4.64 | -3.45 | — | 0.9 |
| EEGIFNet | 1D-Hybrid | 35 | -10.77 | -12.31 | -9.31 | -0.79 | -0.79 | — | 0.9 |
| ResCNN | 1D-CNN | 35 | -14.67 | -16.51 | -12.89 | -8.81 | -9.52 | — | 1.6 |
| CT_DCENet | 1D-Hybrid | 35 | -22.64 | -25.20 | -20.21 | -11.19 | -11.40 | — | 11.9 |
| GCTNet | 1D-Hybrid | 35 | -30.62 | -33.73 | -27.42 | -14.33 | -15.10 | — | 4.5 |

## ablation_zs_raw | SSVEP (`ssvep_ssvep_bench/broadband_deep`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 35 | -4.10 | -5.61 | -2.70 | -2.46 | -0.79 | — | 0.9 |
| EEGIFNet | 1D-Hybrid | 35 | -7.88 | -9.34 | -6.46 | -0.82 | -0.56 | — | 0.9 |
| ResCNN | 1D-CNN | 35 | -11.04 | -12.79 | -9.33 | -7.25 | -7.99 | — | 1.6 |
| CT_DCENet | 1D-Hybrid | 35 | -19.20 | -21.48 | -16.97 | -9.29 | -9.64 | — | 11.9 |
| GCTNet | 1D-Hybrid | 35 | -27.37 | -30.22 | -24.39 | -11.93 | -13.62 | — | 4.5 |

## ablation_zs_raw | SSVEP (`ssvep_ssvep_bench/inband_8_80`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 35 | -7.23 | -8.62 | -5.83 | -4.64 | -3.45 | 0.722 | 0.9 |
| EEGIFNet | 1D-Hybrid | 35 | -11.38 | -12.97 | -9.78 | -0.79 | -0.79 | 0.758 | 0.9 |
| ResCNN | 1D-CNN | 35 | -14.47 | -16.33 | -12.58 | -8.81 | -9.52 | 0.718 | 1.6 |
| CT_DCENet | 1D-Hybrid | 35 | -24.30 | -26.92 | -21.62 | -11.19 | -11.40 | 0.689 | 11.9 |
| GCTNet | 1D-Hybrid | 35 | -31.13 | -34.36 | -27.74 | -14.33 | -15.10 | 0.631 | 4.5 |

## ablation_zs_raw | SSVEP (`ssvep_ssvep_bench/inband_8_80_deep`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 35 | -3.91 | -5.22 | -2.60 | -2.46 | -0.79 | 0.722 | 0.9 |
| EEGIFNet | 1D-Hybrid | 35 | -7.72 | -9.14 | -6.33 | -0.82 | -0.56 | 0.758 | 0.9 |
| ResCNN | 1D-CNN | 35 | -9.77 | -11.17 | -8.35 | -7.25 | -7.99 | 0.718 | 1.6 |
| CT_DCENet | 1D-Hybrid | 35 | -20.70 | -22.97 | -18.37 | -9.29 | -9.64 | 0.689 | 11.9 |
| GCTNet | 1D-Hybrid | 35 | -27.63 | -30.49 | -24.58 | -11.93 | -13.62 | 0.631 | 4.5 |

## ablation_zs_raw | Sleep (`sleep_sleepedf2mass`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 5 | -5.95 | -9.21 | -2.87 | -47.72 | -31.86 | 0.697 | 0.7 |
| ResCNN | 1D-CNN | 5 | -12.74 | -15.05 | -9.98 | -66.28 | -44.59 | 0.644 | 1.6 |
| EEGIFNet | 1D-Hybrid | 5 | -23.90 | -25.90 | -21.90 | -66.82 | -47.34 | 0.635 | 0.8 |
| CT_DCENet | 1D-Hybrid | 5 | -28.02 | -30.50 | -25.55 | -67.79 | -46.72 | 0.572 | 7.8 |
| GCTNet | 1D-Hybrid | 5 | -34.25 | -37.67 | -31.85 | -68.56 | -47.81 | 0.505 | 3.1 |

## track1_zs_aligned | Emotion (`DEAP`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Diff_ADN | 1D-DiffGuided | 20 | +4.02 | +3.05 | +5.00 | -1.67 | +5.51 | 0.832 | 401.0 |
| BandRouteNet | 1D-BandRouting | 20 | +3.55 | +2.57 | +4.58 | -3.08 | +5.37 | 0.818 | 1362.5 |
| DenoFlow_1D | 1D-Flow | 20 | +3.35 | +2.46 | +4.27 | -3.62 | +4.56 | 0.811 | 780.0 |
| BandpassNotch | Classical | 20 | +3.21 | +2.72 | +3.72 | -0.04 | +4.65 | 0.824 | 22.2 |
| MTGNet | 1D-MambaTF | 20 | +2.59 | +1.46 | +3.70 | -3.65 | +4.54 | 0.751 | 6978.5 |
| STAND_Net | 1D-SNN | 20 | +2.23 | +1.33 | +3.18 | -3.57 | +5.14 | 0.784 | 2562.6 |
| EEGDfus | 1D-Diffusion | 20 | +2.05 | +1.19 | +2.95 | -7.75 | +3.45 | 0.744 | 1874.7 |
| EEGIFNet | 1D-Hybrid | 20 | +2.04 | +1.22 | +2.93 | -4.49 | +4.55 | 0.776 | 123.7 |
| EEGDnet | 1D-Transformer | 20 | +1.52 | +0.07 | +2.94 | -4.08 | +5.30 | 0.819 | 120.9 |
| SimpleCNN | 1D-CNN | 20 | +1.37 | +0.23 | +2.52 | -6.98 | +2.90 | 0.756 | 168.0 |
| ResCNN | 1D-CNN | 20 | +1.17 | +0.03 | +2.33 | -7.79 | +2.39 | 0.743 | 155.6 |
| EEGDiR | 1D-SSM/RNN | 20 | +0.55 | -0.40 | +1.55 | -8.50 | +2.62 | 0.700 | 168.0 |
| ASR | Spatial-Classical | 20 | -0.41 | -2.90 | +2.01 | -10.17 | +0.96 | 0.548 | 37.5 |
| CT_DCENet | 1D-Hybrid | 20 | -0.73 | -1.92 | +0.43 | -9.50 | +2.45 | 0.720 | 547.3 |
| GCTNet | 1D-Hybrid | 20 | -1.04 | -2.13 | +0.04 | -9.32 | +2.09 | 0.642 | 259.0 |
| WaveletBayes | Classical | 20 | -2.19 | -3.20 | -1.27 | -5.62 | -2.09 | 0.679 | 9.7 |
| DuoCL | 1D-Hybrid | 20 | -2.76 | -4.63 | -1.10 | -13.84 | -0.12 | 0.621 | 155.2 |

## track1_zs_aligned | MI (`mi_bci/cross_session`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGDnet | 1D-Transformer | 9 | +6.28 | +2.68 | +9.79 | -2.47 | +7.69 | 0.866 | 2.8 |
| Diff_ADN | 1D-DiffGuided | 9 | +6.12 | +3.59 | +8.72 | -2.66 | +5.23 | 0.882 | 16.6 |
| STAND_Net | 1D-SNN | 9 | +5.99 | +2.90 | +9.11 | -3.34 | +5.35 | 0.834 | 112.1 |
| ASR | Spatial-Classical | 9 | +5.61 | +4.13 | +7.07 | +0.08 | +6.68 | 0.808 | 2.0 |
| EEGIFNet | 1D-Hybrid | 9 | +5.55 | +2.18 | +9.03 | -3.99 | +5.61 | 0.828 | 2.7 |
| BandRouteNet | 1D-BandRouting | 9 | +5.33 | +3.04 | +7.58 | -2.24 | +5.79 | 0.880 | 44.1 |
| ResCNN | 1D-CNN | 9 | +5.17 | +2.11 | +8.27 | -5.77 | +2.52 | 0.796 | 4.1 |
| DenoFlow_1D | 1D-Flow | 9 | +4.91 | +2.52 | +7.41 | -3.47 | +3.92 | 0.862 | 27.1 |
| SimpleCNN | 1D-CNN | 9 | +4.49 | +1.47 | +7.60 | -5.90 | +3.03 | 0.803 | 4.2 |
| EEGDiR | 1D-SSM/RNN | 9 | +3.03 | -0.52 | +6.52 | -7.12 | +4.34 | 0.752 | 4.4 |
| MTGNet | 1D-MambaTF | 9 | +2.90 | +0.76 | +5.11 | -7.85 | +3.76 | 0.830 | 244.2 |
| CT_DCENet | 1D-Hybrid | 9 | +2.90 | -0.20 | +6.14 | -7.66 | +6.69 | 0.773 | 19.9 |
| BandpassNotch | Classical | 9 | +1.40 | +0.66 | +2.11 | -0.37 | +0.88 | 0.826 | 11.7 |
| EEGDfus | 1D-Diffusion | 9 | +1.13 | -2.37 | +4.39 | -4.28 | +5.32 | 0.792 | 62.6 |
| WaveletBayes | Classical | 9 | -0.53 | -1.12 | -0.10 | -0.71 | -0.44 | 0.767 | 0.9 |
| GCTNet | 1D-Hybrid | 9 | -1.74 | -3.96 | +0.50 | -9.43 | +0.98 | 0.696 | 7.6 |
| DuoCL | 1D-Hybrid | 9 | -3.71 | -8.36 | +0.78 | -14.54 | +0.82 | 0.649 | 3.3 |

## track1_zs_aligned | SSVEP (`ssvep_ssvep_bench/broadband`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BandpassNotch | Classical | 35 | +0.11 | -0.09 | +0.30 | +0.00 | +0.20 | — | 0.9 |
| ASR | Spatial-Classical | 35 | -0.79 | -1.77 | -0.02 | -0.14 | -2.70 | — | 1.5 |
| Diff_ADN | 1D-DiffGuided | 35 | -3.12 | -4.38 | -1.96 | -0.14 | -0.08 | — | 9.8 |
| BandRouteNet | 1D-BandRouting | 35 | -4.07 | -5.67 | -2.64 | -1.33 | +0.10 | — | 28.5 |
| WaveletBayes | Classical | 35 | -5.86 | -7.12 | -4.73 | -6.02 | -5.87 | — | 0.7 |
| DenoFlow_1D | 1D-Flow | 35 | -6.20 | -7.91 | -4.68 | -0.19 | -0.60 | — | 18.2 |
| MTGNet | 1D-MambaTF | 35 | -7.16 | -8.77 | -5.81 | -7.29 | -6.05 | — | 175.6 |
| EEGDnet | 1D-Transformer | 35 | -7.39 | -8.89 | -5.98 | -5.19 | -3.23 | — | 1.8 |
| STAND_Net | 1D-SNN | 35 | -8.79 | -10.76 | -7.03 | -0.17 | +0.57 | — | 78.0 |
| EEGIFNet | 1D-Hybrid | 35 | -8.99 | -10.31 | -7.75 | -0.90 | -0.98 | — | 1.9 |
| ResCNN | 1D-CNN | 35 | -15.11 | -16.99 | -13.36 | -8.90 | -8.49 | — | 2.6 |
| EEGDiR | 1D-SSM/RNN | 35 | -15.66 | -17.58 | -13.80 | -5.76 | -5.44 | — | 2.9 |
| EEGDfus | 1D-Diffusion | 35 | -16.15 | -18.06 | -14.31 | -3.52 | -5.25 | — | 46.5 |
| SimpleCNN | 1D-CNN | 35 | -17.28 | -19.53 | -15.19 | -8.64 | -8.54 | — | 1.8 |
| CT_DCENet | 1D-Hybrid | 35 | -23.73 | -26.33 | -21.19 | -13.95 | -11.05 | — | 13.4 |
| GCTNet | 1D-Hybrid | 35 | -30.26 | -33.38 | -27.06 | -13.55 | -12.98 | — | 5.6 |
| DuoCL | 1D-Hybrid | 35 | -46.83 | -51.63 | -41.74 | -46.76 | -42.27 | — | 2.2 |

## track1_zs_aligned | SSVEP (`ssvep_ssvep_bench/broadband_deep`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BandpassNotch | Classical | 35 | +0.10 | -0.07 | +0.27 | -0.04 | +0.18 | — | 0.9 |
| ASR | Spatial-Classical | 35 | -0.92 | -2.28 | +0.10 | -0.32 | -3.13 | — | 1.5 |
| Diff_ADN | 1D-DiffGuided | 35 | -1.67 | -2.98 | -0.50 | -0.11 | +0.18 | — | 9.8 |
| BandRouteNet | 1D-BandRouting | 35 | -2.76 | -4.57 | -1.18 | -1.64 | +0.50 | — | 28.5 |
| EEGDnet | 1D-Transformer | 35 | -4.19 | -5.81 | -2.69 | -2.86 | -0.60 | — | 1.8 |
| WaveletBayes | Classical | 35 | -4.56 | -5.79 | -3.49 | -5.04 | -4.36 | — | 0.7 |
| DenoFlow_1D | 1D-Flow | 35 | -4.75 | -6.53 | -3.21 | -0.29 | -0.45 | — | 18.2 |
| EEGIFNet | 1D-Hybrid | 35 | -6.15 | -7.43 | -4.86 | -0.96 | -0.64 | — | 1.9 |
| STAND_Net | 1D-SNN | 35 | -6.22 | -8.02 | -4.56 | -0.14 | +0.75 | — | 78.0 |
| MTGNet | 1D-MambaTF | 35 | -7.07 | -9.01 | -5.40 | -9.86 | -7.98 | — | 175.6 |
| ResCNN | 1D-CNN | 35 | -11.06 | -12.77 | -9.47 | -6.89 | -6.58 | — | 2.6 |
| EEGDiR | 1D-SSM/RNN | 35 | -12.71 | -14.56 | -10.88 | -4.32 | -4.56 | — | 2.9 |
| EEGDfus | 1D-Diffusion | 35 | -13.95 | -15.69 | -12.23 | -3.43 | -5.58 | — | 46.5 |
| SimpleCNN | 1D-CNN | 35 | -14.71 | -16.98 | -12.53 | -8.00 | -7.00 | — | 1.8 |
| CT_DCENet | 1D-Hybrid | 35 | -20.72 | -23.15 | -18.26 | -14.14 | -9.87 | — | 13.4 |
| GCTNet | 1D-Hybrid | 35 | -26.84 | -29.71 | -23.81 | -11.39 | -11.05 | — | 5.6 |
| DuoCL | 1D-Hybrid | 35 | -44.42 | -48.88 | -39.60 | -44.21 | -39.21 | — | 2.2 |

## track1_zs_aligned | SSVEP (`ssvep_ssvep_bench/inband_8_80`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ASR | Spatial-Classical | 35 | +5.05 | +3.96 | +6.14 | -0.14 | -2.70 | 0.808 | 1.5 |
| BandpassNotch | Classical | 35 | +0.26 | +0.10 | +0.44 | +0.00 | +0.20 | 0.725 | 0.9 |
| Diff_ADN | 1D-DiffGuided | 35 | -2.13 | -3.28 | -0.99 | -0.14 | -0.08 | 0.779 | 9.8 |
| BandRouteNet | 1D-BandRouting | 35 | -2.99 | -4.31 | -1.78 | -1.33 | +0.10 | 0.777 | 28.5 |
| MTGNet | 1D-MambaTF | 35 | -4.95 | -6.04 | -3.94 | -7.29 | -6.05 | 0.781 | 175.6 |
| DenoFlow_1D | 1D-Flow | 35 | -5.63 | -7.14 | -4.28 | -0.19 | -0.60 | 0.769 | 18.2 |
| EEGDnet | 1D-Transformer | 35 | -5.64 | -7.10 | -4.25 | -5.19 | -3.23 | 0.730 | 1.8 |
| WaveletBayes | Classical | 35 | -5.75 | -6.71 | -4.89 | -6.02 | -5.87 | 0.666 | 0.7 |
| EEGIFNet | 1D-Hybrid | 35 | -8.30 | -9.55 | -7.07 | -0.90 | -0.98 | 0.754 | 1.9 |
| STAND_Net | 1D-SNN | 35 | -8.42 | -10.18 | -6.78 | -0.17 | +0.57 | 0.759 | 78.0 |
| ResCNN | 1D-CNN | 35 | -13.85 | -15.70 | -12.05 | -8.90 | -8.49 | 0.721 | 2.6 |
| EEGDiR | 1D-SSM/RNN | 35 | -14.51 | -16.25 | -12.75 | -5.76 | -5.44 | 0.707 | 2.9 |
| EEGDfus | 1D-Diffusion | 35 | -15.82 | -17.76 | -13.90 | -3.52 | -5.25 | 0.718 | 46.5 |
| SimpleCNN | 1D-CNN | 35 | -16.18 | -18.27 | -14.19 | -8.64 | -8.54 | 0.714 | 1.8 |
| CT_DCENet | 1D-Hybrid | 35 | -22.32 | -24.87 | -19.76 | -13.95 | -11.05 | 0.696 | 13.4 |
| GCTNet | 1D-Hybrid | 35 | -28.24 | -31.31 | -24.99 | -13.55 | -12.98 | 0.639 | 5.6 |
| DuoCL | 1D-Hybrid | 35 | -42.08 | -46.80 | -37.12 | -46.76 | -42.27 | 0.509 | 2.2 |

## track1_zs_aligned | SSVEP (`ssvep_ssvep_bench/inband_8_80_deep`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ASR | Spatial-Classical | 35 | +7.20 | +5.67 | +8.67 | -0.32 | -3.13 | 0.808 | 1.5 |
| BandpassNotch | Classical | 35 | +0.33 | +0.17 | +0.49 | -0.04 | +0.18 | 0.725 | 0.9 |
| Diff_ADN | 1D-DiffGuided | 35 | +0.03 | -0.99 | +1.00 | -0.11 | +0.18 | 0.779 | 9.8 |
| BandRouteNet | 1D-BandRouting | 35 | -0.92 | -2.23 | +0.31 | -1.64 | +0.50 | 0.777 | 28.5 |
| EEGDnet | 1D-Transformer | 35 | -1.80 | -3.08 | -0.64 | -2.86 | -0.60 | 0.730 | 1.8 |
| DenoFlow_1D | 1D-Flow | 35 | -3.28 | -4.66 | -2.02 | -0.29 | -0.45 | 0.769 | 18.2 |
| MTGNet | 1D-MambaTF | 35 | -3.38 | -4.43 | -2.39 | -9.86 | -7.98 | 0.781 | 175.6 |
| WaveletBayes | Classical | 35 | -4.26 | -5.01 | -3.60 | -5.04 | -4.36 | 0.666 | 0.7 |
| STAND_Net | 1D-SNN | 35 | -4.74 | -6.17 | -3.37 | -0.14 | +0.75 | 0.759 | 78.0 |
| EEGIFNet | 1D-Hybrid | 35 | -5.01 | -6.10 | -3.92 | -0.96 | -0.64 | 0.754 | 1.9 |
| ResCNN | 1D-CNN | 35 | -8.75 | -10.11 | -7.42 | -6.89 | -6.58 | 0.721 | 2.6 |
| EEGDiR | 1D-SSM/RNN | 35 | -10.59 | -12.18 | -8.98 | -4.32 | -4.56 | 0.707 | 2.9 |
| EEGDfus | 1D-Diffusion | 35 | -12.19 | -13.71 | -10.67 | -3.43 | -5.58 | 0.718 | 46.5 |
| SimpleCNN | 1D-CNN | 35 | -12.40 | -14.20 | -10.60 | -8.00 | -7.00 | 0.714 | 1.8 |
| CT_DCENet | 1D-Hybrid | 35 | -18.27 | -20.49 | -15.98 | -14.14 | -9.87 | 0.696 | 13.4 |
| GCTNet | 1D-Hybrid | 35 | -23.49 | -26.13 | -20.69 | -11.39 | -11.05 | 0.639 | 5.6 |
| DuoCL | 1D-Hybrid | 35 | -38.01 | -42.32 | -33.38 | -44.21 | -39.21 | 0.509 | 2.2 |

## track1_zs_aligned | Sleep (`sleep_mass2sleepedf`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BandpassNotch | Classical | 2 | +0.26 | -0.04 | +0.56 | -1.47 | +0.54 | 0.817 | 0.8 |
| WaveletBayes | Classical | 2 | -1.01 | -1.03 | -0.99 | -0.93 | -0.68 | 0.814 | 0.5 |

## track1_zs_aligned | Sleep (`sleep_sleepedf2mass`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BandpassNotch | Classical | 5 | +3.60 | +2.75 | +4.51 | -1.13 | +3.50 | 0.781 | 0.7 |
| WaveletBayes | Classical | 5 | +0.08 | -0.14 | +0.30 | -0.75 | +0.05 | 0.800 | 0.7 |
| BandRouteNet | 1D-BandRouting | 5 | -2.56 | -4.76 | -0.22 | -48.77 | -30.72 | 0.723 | 19.9 |
| Diff_ADN | 1D-DiffGuided | 5 | -2.63 | -5.35 | -0.64 | -48.16 | -25.09 | 0.734 | 5.5 |
| EEGDnet | 1D-Transformer | 5 | -5.10 | -8.77 | -1.44 | -46.83 | -27.68 | 0.684 | 1.2 |
| DenoFlow_1D | 1D-Flow | 5 | -9.04 | -11.15 | -6.97 | -60.86 | -41.78 | 0.716 | 10.3 |
| ResCNN | 1D-CNN | 5 | -12.26 | -14.44 | -10.03 | -66.06 | -45.66 | 0.649 | 1.9 |
| SimpleCNN | 1D-CNN | 5 | -13.73 | -16.75 | -10.80 | -66.35 | -45.61 | 0.647 | 1.4 |
| EEGIFNet | 1D-Hybrid | 5 | -22.61 | -24.94 | -20.29 | -66.68 | -46.86 | 0.621 | 1.2 |
| CT_DCENet | 1D-Hybrid | 5 | -26.34 | -29.30 | -23.48 | -67.48 | -46.64 | 0.576 | 8.7 |
| STAND_Net | 1D-SNN | 5 | -27.39 | -28.82 | -26.52 | -66.93 | -46.92 | 0.574 | 42.9 |
| MTGNet | 1D-MambaTF | 5 | -28.02 | -30.03 | -26.13 | -68.03 | -47.49 | 0.564 | 99.9 |
| DuoCL | 1D-Hybrid | 5 | -28.57 | -31.25 | -25.90 | -66.88 | -44.52 | 0.559 | 1.5 |
| EEGDfus | 1D-Diffusion | 5 | -31.26 | -34.64 | -28.54 | -68.31 | -47.64 | 0.558 | 29.2 |
| EEGDiR | 1D-SSM/RNN | 5 | -32.51 | -35.78 | -29.93 | -67.55 | -47.21 | 0.519 | 1.9 |
| GCTNet | 1D-Hybrid | 5 | -33.53 | -36.77 | -30.89 | -68.21 | -47.56 | 0.502 | 3.5 |

## track2_ft_aligned | Emotion (`DEAP`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DenoFlow_1D | 1D-Flow | 20 | +10.36 | +8.60 | +11.99 | -0.01 | +12.48 | 0.951 | 764.1 |
| MTGNet | 1D-MambaTF | 20 | +10.31 | +8.59 | +11.88 | +0.13 | +12.47 | 0.942 | 7111.5 |
| GCTNet | 1D-Hybrid | 20 | +9.71 | +8.09 | +11.26 | +0.02 | +12.24 | 0.938 | 252.1 |
| BandRouteNet | 1D-BandRouting | 20 | +8.93 | +7.48 | +10.30 | -0.74 | +11.14 | 0.939 | 1327.3 |
| Diff_ADN | 1D-DiffGuided | 20 | +8.67 | +7.30 | +10.01 | -0.93 | +11.44 | 0.937 | 420.4 |
| ResCNN | 1D-CNN | 20 | +7.25 | +6.14 | +8.32 | -1.46 | +9.14 | 0.919 | 150.3 |
| STAND_Net | 1D-SNN | 20 | +7.20 | +5.96 | +8.39 | -1.47 | +9.14 | 0.922 | 2557.5 |
| EEGIFNet | 1D-Hybrid | 20 | +6.60 | +5.55 | +7.62 | -1.75 | +8.61 | 0.915 | 134.5 |
| CT_DCENet | 1D-Hybrid | 20 | +6.30 | +5.24 | +7.37 | -2.88 | +8.55 | 0.912 | 533.5 |
| SimpleCNN | 1D-CNN | 20 | +6.14 | +5.32 | +6.96 | -1.46 | +7.95 | 0.900 | 161.4 |
| EEGDiR | 1D-SSM/RNN | 20 | +6.05 | +5.08 | +6.99 | -2.31 | +7.75 | 0.899 | 144.9 |
| EEGDnet | 1D-Transformer | 20 | +5.85 | +4.83 | +6.87 | -2.03 | +7.45 | 0.898 | 113.2 |
| DenoFlow_MC | MultiCh-Flow | 20 | +5.32 | +3.35 | +7.24 | -2.02 | +5.69 | — | 56.7 |
| EEGDfus | 1D-Diffusion | 20 | +5.01 | +4.13 | +5.96 | -1.75 | +6.24 | 0.856 | 1808.2 |
| DuoCL | 1D-Hybrid | 20 | +0.67 | -1.87 | +3.16 | -10.74 | +3.31 | 0.885 | 146.7 |

## track2_ft_aligned | MI (`mi_bci/cross_session`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DenoFlow_MC | MultiCh-Flow | 9 | +9.07 | +5.53 | +12.56 | -1.22 | +13.05 | — | 12.8 |
| Diff_ADN | 1D-DiffGuided | 9 | +7.14 | +4.45 | +9.86 | -0.23 | +8.96 | 0.898 | 19.1 |
| STAND_Net | 1D-SNN | 9 | +6.97 | +3.96 | +9.94 | -0.62 | +8.91 | 0.886 | 95.9 |
| BandRouteNet | 1D-BandRouting | 9 | +6.89 | +4.04 | +9.65 | -0.75 | +8.98 | 0.897 | 46.1 |
| EEGIFNet | 1D-Hybrid | 9 | +6.82 | +4.11 | +9.54 | -0.48 | +8.92 | 0.890 | 3.7 |
| DenoFlow_1D | 1D-Flow | 9 | +6.68 | +3.17 | +9.93 | -1.60 | +9.68 | 0.905 | 29.5 |
| ResCNN | 1D-CNN | 9 | +6.28 | +3.60 | +8.96 | -1.23 | +8.52 | 0.887 | 5.8 |
| GCTNet | 1D-Hybrid | 9 | +6.00 | +2.52 | +9.29 | -2.10 | +9.21 | 0.880 | 9.7 |
| SimpleCNN | 1D-CNN | 9 | +5.95 | +3.17 | +8.80 | -1.23 | +7.70 | 0.881 | 5.2 |
| EEGDiR | 1D-SSM/RNN | 9 | +5.93 | +2.91 | +8.92 | -1.70 | +7.86 | 0.875 | 9.1 |
| EEGDnet | 1D-Transformer | 9 | +5.60 | +2.54 | +8.58 | -1.76 | +8.08 | 0.868 | 3.9 |
| MTGNet | 1D-MambaTF | 9 | +5.24 | +2.80 | +7.76 | -0.48 | +9.07 | 0.885 | 303.4 |
| DuoCL | 1D-Hybrid | 9 | +4.54 | +0.18 | +8.49 | -4.36 | +7.59 | 0.840 | 6.2 |
| CT_DCENet | 1D-Hybrid | 9 | +3.51 | +1.52 | +5.36 | -5.17 | +6.41 | 0.880 | 20.0 |
| EEGDfus | 1D-Diffusion | 9 | -8.97 | -11.67 | -6.52 | -16.40 | -4.67 | 0.804 | 64.0 |

## track2_ft_aligned | SSVEP (`ssvep_ssvep_bench/broadband`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DenoFlow_MC | MultiCh-Flow | 35 | +2.08 | +1.21 | +2.93 | -0.33 | +3.36 | — | 2.5 |
| Diff_ADN | 1D-DiffGuided | 35 | -1.91 | -3.52 | -0.57 | -2.81 | -0.16 | — | 10.5 |
| SimpleCNN | 1D-CNN | 35 | -2.48 | -3.32 | -1.67 | -3.31 | -0.95 | — | 1.7 |
| EEGDnet | 1D-Transformer | 35 | -2.78 | -3.59 | -1.99 | -3.55 | -0.53 | — | 1.7 |
| STAND_Net | 1D-SNN | 35 | -2.96 | -4.48 | -1.71 | -3.76 | -1.56 | — | 63.1 |
| EEGIFNet | 1D-Hybrid | 35 | -4.11 | -5.72 | -2.76 | -5.55 | -1.87 | — | 1.7 |
| EEGDiR | 1D-SSM/RNN | 35 | -4.17 | -5.22 | -3.17 | -4.74 | -2.08 | — | 2.7 |
| ResCNN | 1D-CNN | 35 | -4.17 | -5.58 | -2.98 | -5.24 | -1.87 | — | 2.5 |
| CT_DCENet | 1D-Hybrid | 35 | -6.95 | -8.56 | -5.48 | -7.98 | -4.71 | — | 13.4 |
| GCTNet | 1D-Hybrid | 35 | -7.04 | -8.87 | -5.38 | -8.52 | -4.52 | — | 5.2 |
| BandRouteNet | 1D-BandRouting | 35 | -7.27 | -9.50 | -5.25 | -8.52 | -4.63 | — | 28.0 |
| DenoFlow_1D | 1D-Flow | 35 | -8.34 | -10.72 | -6.25 | -10.12 | -5.27 | — | 19.7 |
| MTGNet | 1D-MambaTF | 35 | -9.59 | -11.77 | -7.58 | -8.81 | -6.13 | — | 191.9 |
| DuoCL | 1D-Hybrid | 35 | -18.56 | -21.30 | -15.69 | -19.88 | -15.57 | — | 2.2 |
| EEGDfus | 1D-Diffusion | 35 | -27.95 | -31.10 | -24.89 | -26.19 | -25.98 | — | 45.8 |

## track2_ft_aligned | SSVEP (`ssvep_ssvep_bench/broadband_deep`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DenoFlow_MC | MultiCh-Flow | 35 | +3.62 | +2.65 | +4.57 | -0.32 | +6.05 | — | 2.5 |
| Diff_ADN | 1D-DiffGuided | 35 | -0.12 | -1.81 | +1.22 | -2.14 | +3.02 | — | 10.5 |
| SimpleCNN | 1D-CNN | 35 | -0.97 | -1.92 | -0.09 | -2.29 | +1.30 | — | 1.7 |
| EEGDnet | 1D-Transformer | 35 | -1.47 | -2.32 | -0.60 | -2.21 | +1.90 | — | 1.7 |
| STAND_Net | 1D-SNN | 35 | -1.56 | -3.27 | -0.15 | -3.36 | +1.36 | — | 63.1 |
| ResCNN | 1D-CNN | 35 | -2.76 | -4.30 | -1.45 | -5.04 | +0.23 | — | 2.5 |
| EEGDiR | 1D-SSM/RNN | 35 | -2.97 | -4.17 | -1.86 | -3.89 | -0.30 | — | 2.7 |
| EEGIFNet | 1D-Hybrid | 35 | -3.20 | -5.17 | -1.53 | -5.64 | +0.10 | — | 1.7 |
| GCTNet | 1D-Hybrid | 35 | -6.02 | -8.32 | -4.00 | -8.71 | -2.56 | — | 5.2 |
| BandRouteNet | 1D-BandRouting | 35 | -7.24 | -9.84 | -4.88 | -9.89 | -3.37 | — | 28.0 |
| CT_DCENet | 1D-Hybrid | 35 | -7.31 | -9.48 | -5.28 | -9.46 | -4.21 | — | 13.4 |
| DenoFlow_1D | 1D-Flow | 35 | -8.33 | -11.03 | -5.88 | -11.07 | -4.44 | — | 19.7 |
| MTGNet | 1D-MambaTF | 35 | -9.41 | -11.78 | -7.19 | -9.43 | -4.42 | — | 191.9 |
| DuoCL | 1D-Hybrid | 35 | -11.12 | -13.76 | -8.58 | -12.50 | -7.23 | — | 2.2 |
| EEGDfus | 1D-Diffusion | 35 | -28.03 | -31.37 | -24.73 | -27.36 | -25.96 | — | 45.8 |

## track2_ft_aligned | SSVEP (`ssvep_ssvep_bench/inband_8_80`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DenoFlow_MC | MultiCh-Flow | 35 | +7.67 | +6.06 | +9.26 | -0.33 | +3.36 | — | 2.5 |
| Diff_ADN | 1D-DiffGuided | 35 | +0.71 | -0.38 | +1.67 | -2.81 | -0.16 | 0.812 | 10.5 |
| EEGDnet | 1D-Transformer | 35 | -0.50 | -1.32 | +0.30 | -3.55 | -0.53 | 0.746 | 1.7 |
| STAND_Net | 1D-SNN | 35 | -0.87 | -1.96 | +0.12 | -3.76 | -1.56 | 0.800 | 63.1 |
| SimpleCNN | 1D-CNN | 35 | -0.90 | -1.58 | -0.26 | -3.31 | -0.95 | 0.780 | 1.7 |
| EEGIFNet | 1D-Hybrid | 35 | -2.04 | -3.32 | -0.90 | -5.55 | -1.87 | 0.794 | 1.7 |
| EEGDiR | 1D-SSM/RNN | 35 | -2.12 | -2.92 | -1.31 | -4.74 | -2.08 | 0.756 | 2.7 |
| ResCNN | 1D-CNN | 35 | -2.28 | -3.29 | -1.39 | -5.24 | -1.87 | 0.792 | 2.5 |
| BandRouteNet | 1D-BandRouting | 35 | -4.13 | -5.93 | -2.45 | -8.52 | -4.63 | 0.782 | 28.0 |
| GCTNet | 1D-Hybrid | 35 | -4.45 | -5.84 | -3.13 | -8.52 | -4.52 | 0.772 | 5.2 |
| CT_DCENet | 1D-Hybrid | 35 | -4.50 | -5.73 | -3.32 | -7.98 | -4.71 | 0.786 | 13.4 |
| DenoFlow_1D | 1D-Flow | 35 | -5.64 | -7.69 | -3.84 | -10.12 | -5.27 | 0.773 | 19.7 |
| MTGNet | 1D-MambaTF | 35 | -7.64 | -9.50 | -5.84 | -8.81 | -6.13 | 0.747 | 191.9 |
| DuoCL | 1D-Hybrid | 35 | -14.70 | -17.09 | -12.16 | -19.88 | -15.57 | 0.681 | 2.2 |
| EEGDfus | 1D-Diffusion | 35 | -28.14 | -31.11 | -25.10 | -26.19 | -25.98 | 0.663 | 45.8 |

## track2_ft_aligned | SSVEP (`ssvep_ssvep_bench/inband_8_80_deep`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DenoFlow_MC | MultiCh-Flow | 35 | +12.06 | +10.07 | +14.03 | -0.32 | +6.05 | — | 2.5 |
| Diff_ADN | 1D-DiffGuided | 35 | +4.13 | +3.26 | +4.96 | -2.14 | +3.02 | 0.812 | 10.5 |
| STAND_Net | 1D-SNN | 35 | +2.62 | +1.57 | +3.65 | -3.36 | +1.36 | 0.800 | 63.1 |
| EEGDnet | 1D-Transformer | 35 | +2.49 | +1.63 | +3.40 | -2.21 | +1.90 | 0.746 | 1.7 |
| SimpleCNN | 1D-CNN | 35 | +1.57 | +0.90 | +2.25 | -2.29 | +1.30 | 0.780 | 1.7 |
| EEGDiR | 1D-SSM/RNN | 35 | +0.71 | -0.13 | +1.59 | -3.89 | -0.30 | 0.756 | 2.7 |
| EEGIFNet | 1D-Hybrid | 35 | +0.66 | -0.65 | +1.90 | -5.64 | +0.10 | 0.794 | 1.7 |
| ResCNN | 1D-CNN | 35 | +0.60 | -0.32 | +1.49 | -5.04 | +0.23 | 0.792 | 2.5 |
| GCTNet | 1D-Hybrid | 35 | -1.61 | -3.00 | -0.21 | -8.71 | -2.56 | 0.772 | 5.2 |
| BandRouteNet | 1D-BandRouting | 35 | -2.04 | -3.88 | -0.24 | -9.89 | -3.37 | 0.782 | 28.0 |
| CT_DCENet | 1D-Hybrid | 35 | -3.01 | -4.54 | -1.48 | -9.46 | -4.21 | 0.786 | 13.4 |
| DenoFlow_1D | 1D-Flow | 35 | -3.57 | -5.59 | -1.65 | -11.07 | -4.44 | 0.773 | 19.7 |
| MTGNet | 1D-MambaTF | 35 | -5.13 | -7.03 | -3.22 | -9.43 | -4.42 | 0.747 | 191.9 |
| DuoCL | 1D-Hybrid | 35 | -6.02 | -7.93 | -3.97 | -12.50 | -7.23 | 0.681 | 2.2 |
| EEGDfus | 1D-Diffusion | 35 | -26.35 | -28.98 | -23.52 | -27.36 | -25.96 | 0.663 | 45.8 |

## track2_ft_aligned | Sleep (`sleep_sleepedf2mass`) [P1 frozen_clean]

| model | family | n_units | gain_pp | ci_lo_pp | ci_hi_pp | clean_pres_pp | comp_gain_pp | cc | lat_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MTGNet | 1D-MambaTF | 5 | +16.94 | +13.62 | +21.33 | -1.58 | +6.37 | 0.815 | 98.0 |
| DenoFlow_1D | 1D-Flow | 5 | +16.44 | +13.21 | +21.21 | -2.64 | +7.74 | 0.824 | 9.6 |
| BandRouteNet | 1D-BandRouting | 5 | +15.18 | +12.13 | +20.10 | -3.67 | +5.55 | 0.820 | 20.0 |
| DenoFlow_MC | MultiCh-Flow | 5 | +15.02 | +10.10 | +19.73 | -3.84 | +4.78 | — | 8.5 |
| GCTNet | 1D-Hybrid | 5 | +14.33 | +10.62 | +20.13 | -4.65 | +5.99 | 0.816 | 3.5 |
| Diff_ADN | 1D-DiffGuided | 5 | +13.59 | +10.72 | +18.12 | -4.30 | +4.32 | 0.815 | 5.3 |
| ResCNN | 1D-CNN | 5 | +12.21 | +8.30 | +17.87 | -4.61 | +3.79 | 0.813 | 1.8 |
| STAND_Net | 1D-SNN | 5 | +12.20 | +8.38 | +17.70 | -5.82 | +4.84 | 0.814 | 43.3 |
| SimpleCNN | 1D-CNN | 5 | +11.28 | +7.51 | +16.72 | -4.70 | +3.57 | 0.807 | 1.3 |
| CT_DCENet | 1D-Hybrid | 5 | +11.27 | +7.70 | +16.35 | -6.13 | -1.00 | 0.804 | 8.1 |
| EEGIFNet | 1D-Hybrid | 5 | +10.95 | +7.20 | +16.45 | -5.24 | +3.02 | 0.811 | 1.2 |
| EEGDiR | 1D-SSM/RNN | 5 | +8.42 | +4.57 | +13.85 | -7.30 | +0.81 | 0.800 | 1.8 |
| DuoCL | 1D-Hybrid | 5 | +6.87 | +3.56 | +11.83 | -11.01 | -2.46 | 0.804 | 1.5 |
| EEGDnet | 1D-Transformer | 5 | +4.45 | +0.82 | +8.81 | -9.86 | -4.66 | 0.798 | 1.2 |
| EEGDfus | 1D-Diffusion | 5 | -3.43 | -6.82 | +0.10 | -16.68 | -2.44 | 0.624 | 29.9 |
