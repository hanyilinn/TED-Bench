# Phase 5: BandRouteNet (TriX-EEG #1) vs. DenoFlow-ComplexSpec & 2x2 Factorial Disentanglement

| Task | Dataset | Paradigm | Method | Decoder | N | Clean % | Clean Δ (pp) | All-4 Gain (pp) [95% CI] | Harm % | Composite EOG+EMG (pp) | DS | FS | CNL ↓ | Clean Leak ↓ | Lat (ms) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mi | mi_bci | cross_session | DenoFlow_MC_ComplexSpec | frozen_clean/none/EEGNetRef | 9 | 49.27 | -0.85 | +10.81 [+6.21, +15.56] | 0.0% | +13.88 | — | — | — | — | — |
| mi | mi_bci | cross_session | DenoFlow_MC_ComplexSpec | frozen_clean/none/IFNet | 9 | 76.70 | -1.58 | +7.34 [+4.85, +9.55] | 11.1% | +12.23 | — | — | — | — | — |
| mi | mi_bci | cross_session | DenoFlow_MC_ComplexSpec | noise_augmented/none/EEGNetRef | 9 | 41.74 | -0.39 | +4.29 [+1.14, +7.68] | 11.1% | +5.99 | — | — | — | — | — |
| mi | mi_bci | cross_session | DenoFlow_MC_ComplexSpec | noise_augmented/none/IFNet | 9 | 70.56 | -0.35 | +8.06 [+6.42, +9.92] | 0.0% | +10.28 | — | — | — | — | — |
| mi | mi_bci | cross_session | BandRouteNet_TaskBlind | frozen_clean/none/EEGNetRef | 9 | 49.27 | -0.27 | +8.25 [+4.34, +12.29] | 0.0% | +8.72 | 0.607 | 0.634 | 0.155 | 0.178 | 80.7 |
| mi | mi_bci | cross_session | BandRouteNet_TaskBlind | frozen_clean/none/IFNet | 9 | 76.70 | -1.00 | +3.63 [+2.15, +4.92] | 11.1% | +7.51 | 0.607 | 0.634 | 0.155 | 0.178 | 80.7 |
| mi | mi_bci | cross_session | BandRouteNet_TaskBlind | noise_augmented/none/EEGNetRef | 9 | 41.74 | -0.54 | +3.12 [+0.46, +6.04] | 22.2% | +3.25 | 0.607 | 0.634 | 0.155 | 0.178 | 80.7 |
| mi | mi_bci | cross_session | BandRouteNet_TaskBlind | noise_augmented/none/IFNet | 9 | 70.56 | -0.19 | +4.57 [+3.06, +6.17] | 0.0% | +6.93 | 0.607 | 0.634 | 0.155 | 0.178 | 80.7 |
| mi | mi_bci | cross_session | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/EEGNetRef | 9 | 49.27 | -1.08 | +8.11 [+4.01, +12.21] | 0.0% | +8.49 | 0.600 | 0.631 | 0.176 | 0.186 | 86.3 |
| mi | mi_bci | cross_session | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/IFNet | 9 | 76.70 | -2.43 | +2.89 [+0.24, +4.69] | 11.1% | +6.43 | 0.600 | 0.631 | 0.176 | 0.186 | 86.3 |
| mi | mi_bci | cross_session | BandRouteNet_TaskBlind_ComplexSpec | noise_augmented/none/EEGNetRef | 9 | 41.74 | -0.46 | +2.92 [+0.21, +5.93] | 33.3% | +2.92 | 0.600 | 0.631 | 0.176 | 0.186 | 86.3 |
| mi | mi_bci | cross_session | BandRouteNet_TaskBlind_ComplexSpec | noise_augmented/none/IFNet | 9 | 70.56 | -1.47 | +4.10 [+1.97, +6.13] | 11.1% | +5.88 | 0.600 | 0.631 | 0.176 | 0.186 | 86.3 |
| mi | mi_bci | cross_session | BandRouteNet_EEGDN_Oracle | frozen_clean/none/EEGNetRef | 9 | 49.27 | -5.36 | +7.26 [+3.18, +11.51] | 0.0% | +3.80 | 0.577 | 0.639 | 0.269 | 0.483 | — |
| mi | mi_bci | cross_session | BandRouteNet_EEGDN_Oracle | frozen_clean/none/IFNet | 9 | 76.70 | -0.42 | +2.48 [+1.59, +3.40] | 11.1% | +3.20 | 0.577 | 0.639 | 0.269 | 0.483 | — |
| mi | mi_bci | cross_session | BandRouteNet_EEGDN_Oracle | noise_augmented/none/EEGNetRef | 9 | 41.74 | -2.39 | +2.04 [-0.44, +4.87] | 55.6% | +1.38 | 0.577 | 0.639 | 0.269 | 0.483 | — |
| mi | mi_bci | cross_session | BandRouteNet_EEGDN_Oracle | noise_augmented/none/IFNet | 9 | 70.56 | +0.08 | +4.00 [+2.37, +5.91] | 0.0% | +3.76 | 0.577 | 0.639 | 0.269 | 0.483 | — |
| ssvep | ssvep_bench | beta2bench|broadband | DenoFlow_MC_Flow_MSE | frozen_clean/none/CNNFormer | 35 | 67.14 | -0.57 | +4.76 [+3.46, +6.06] | 8.6% | +7.81 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|broadband | DenoFlow_MC_Flow_MSE | frozen_clean/none/FBCCA | 35 | 62.50 | -1.00 | -0.63 [-1.28, +0.01] | 54.3% | -1.19 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|broadband | DenoFlow_MC_Flow_MSE | frozen_clean/none/SSVEPformer | 35 | 81.07 | -0.07 | +2.46 [+1.79, +3.11] | 17.1% | +3.83 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|broadband | DenoFlow_MC_Flow_MSE | noise_augmented/none/CNNFormer | 35 | 63.71 | -1.21 | +2.29 [+1.42, +3.10] | 14.3% | +4.21 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | DenoFlow_MC_Flow_MSE | frozen_clean/none/CNNFormer | 35 | 67.14 | -0.57 | +14.56 [+12.01, +17.12] | 2.9% | +7.81 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | DenoFlow_MC_Flow_MSE | frozen_clean/none/FBCCA | 35 | 62.50 | -1.00 | -0.66 [-1.41, +0.10] | 65.7% | -1.19 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | DenoFlow_MC_Flow_MSE | frozen_clean/none/SSVEPformer | 35 | 81.07 | -0.07 | +9.54 [+8.17, +10.90] | 0.0% | +3.83 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | DenoFlow_MC_Flow_MSE | noise_augmented/none/CNNFormer | 35 | 63.71 | -1.21 | +11.19 [+9.36, +12.88] | 2.9% | +4.21 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|broadband | DenoFlow_MC_ComplexSpec | frozen_clean/none/CNNFormer | 35 | 67.14 | -0.50 | +4.75 [+3.47, +6.02] | 11.4% | +8.12 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|broadband | DenoFlow_MC_ComplexSpec | frozen_clean/none/FBCCA | 35 | 62.50 | -0.36 | -1.01 [-1.68, -0.33] | 74.3% | -2.02 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|broadband | DenoFlow_MC_ComplexSpec | frozen_clean/none/SSVEPformer | 35 | 81.07 | -0.14 | +2.48 [+1.84, +3.11] | 8.6% | +3.98 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|broadband | DenoFlow_MC_ComplexSpec | noise_augmented/none/CNNFormer | 35 | 63.71 | -0.57 | +2.51 [+1.67, +3.30] | 11.4% | +4.12 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | DenoFlow_MC_ComplexSpec | frozen_clean/none/CNNFormer | 35 | 67.14 | -0.50 | +14.27 [+11.77, +16.79] | 5.7% | +8.12 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | DenoFlow_MC_ComplexSpec | frozen_clean/none/FBCCA | 35 | 62.50 | -0.36 | -1.12 [-1.95, -0.30] | 71.4% | -2.02 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | DenoFlow_MC_ComplexSpec | frozen_clean/none/SSVEPformer | 35 | 81.07 | -0.14 | +9.85 [+8.37, +11.28] | 0.0% | +3.98 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | DenoFlow_MC_ComplexSpec | noise_augmented/none/CNNFormer | 35 | 63.71 | -0.57 | +11.23 [+9.44, +12.91] | 2.9% | +4.12 | — | — | — | — | — |
| ssvep | ssvep_bench | beta2bench|broadband | BandRouteNet_TaskBlind | frozen_clean/none/CNNFormer | 35 | 67.14 | -8.86 | -4.79 [-7.38, -2.35] | 77.1% | -0.76 | — | — | — | 0.324 | 46.0 |
| ssvep | ssvep_bench | beta2bench|broadband | BandRouteNet_TaskBlind | frozen_clean/none/FBCCA | 35 | 62.50 | -4.79 | -6.14 [-8.67, -3.65] | 88.6% | -5.83 | — | — | — | 0.324 | 46.0 |
| ssvep | ssvep_bench | beta2bench|broadband | BandRouteNet_TaskBlind | frozen_clean/none/SSVEPformer | 35 | 81.07 | -2.64 | -1.76 [-3.68, -0.11] | 57.1% | +0.24 | — | — | — | 0.324 | 46.0 |
| ssvep | ssvep_bench | beta2bench|broadband | BandRouteNet_TaskBlind | noise_augmented/none/CNNFormer | 35 | 63.71 | -6.79 | -5.29 [-7.41, -3.45] | 80.0% | -4.00 | — | — | — | 0.324 | 46.0 |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | BandRouteNet_TaskBlind | frozen_clean/none/CNNFormer | 35 | 67.14 | -8.86 | +0.36 [-1.40, +2.11] | 48.6% | -0.76 | 0.484 | 0.576 | 0.323 | 0.324 | 46.0 |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | BandRouteNet_TaskBlind | frozen_clean/none/FBCCA | 35 | 62.50 | -4.79 | -7.05 [-9.45, -4.66] | 88.6% | -5.83 | 0.484 | 0.576 | 0.323 | 0.324 | 46.0 |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | BandRouteNet_TaskBlind | frozen_clean/none/SSVEPformer | 35 | 81.07 | -2.64 | +1.05 [-0.67, +2.55] | 20.0% | +0.24 | 0.484 | 0.576 | 0.323 | 0.324 | 46.0 |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | BandRouteNet_TaskBlind | noise_augmented/none/CNNFormer | 35 | 63.71 | -6.79 | -0.79 [-2.49, +0.83] | 57.1% | -4.00 | 0.484 | 0.576 | 0.323 | 0.324 | 46.0 |
| ssvep | ssvep_bench | beta2bench|broadband | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/CNNFormer | 35 | 67.14 | -15.57 | -11.25 [-15.32, -7.53] | 88.6% | -7.02 | — | — | — | 0.415 | 46.4 |
| ssvep | ssvep_bench | beta2bench|broadband | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/FBCCA | 35 | 62.50 | -7.93 | -8.90 [-12.15, -5.77] | 88.6% | -9.36 | — | — | — | 0.415 | 46.4 |
| ssvep | ssvep_bench | beta2bench|broadband | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/SSVEPformer | 35 | 81.07 | -4.64 | -3.96 [-6.33, -1.96] | 80.0% | -2.07 | — | — | — | 0.415 | 46.4 |
| ssvep | ssvep_bench | beta2bench|broadband | BandRouteNet_TaskBlind_ComplexSpec | noise_augmented/none/CNNFormer | 35 | 63.71 | -13.43 | -11.24 [-14.38, -8.50] | 94.3% | -9.55 | — | — | — | 0.415 | 46.4 |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/CNNFormer | 35 | 67.14 | -15.57 | -4.93 [-7.75, -2.30] | 68.6% | -7.02 | 0.442 | 0.568 | 0.435 | 0.415 | 46.4 |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/FBCCA | 35 | 62.50 | -7.93 | -10.19 [-13.29, -7.16] | 91.4% | -9.36 | 0.442 | 0.568 | 0.435 | 0.415 | 46.4 |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/SSVEPformer | 35 | 81.07 | -4.64 | -0.54 [-2.49, +1.13] | 37.1% | -2.07 | 0.442 | 0.568 | 0.435 | 0.415 | 46.4 |
| ssvep | ssvep_bench | beta2bench|inband_8_80 | BandRouteNet_TaskBlind_ComplexSpec | noise_augmented/none/CNNFormer | 35 | 63.71 | -13.43 | -5.99 [-8.50, -3.61] | 77.1% | -9.55 | 0.442 | 0.568 | 0.435 | 0.415 | 46.4 |
| ssvep | ssvep_beta | bench2beta|broadband | DenoFlow_MC_Flow_MSE | frozen_clean/none/CNNFormer | 70 | 31.04 | -0.64 | +1.23 [+0.16, +2.24] | 35.7% | +1.26 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|broadband | DenoFlow_MC_Flow_MSE | frozen_clean/none/FBCCA | 70 | 59.75 | -0.96 | -1.06 [-1.98, -0.31] | 58.6% | -1.38 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|broadband | DenoFlow_MC_Flow_MSE | frozen_clean/none/SSVEPformer | 70 | 71.64 | -0.07 | +4.12 [+3.42, +4.82] | 4.3% | +8.54 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|broadband | DenoFlow_MC_Flow_MSE | noise_augmented/none/CNNFormer | 70 | 25.43 | -0.96 | +0.89 [+0.13, +1.65] | 37.1% | +0.57 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | DenoFlow_MC_Flow_MSE | frozen_clean/none/CNNFormer | 70 | 31.04 | -0.64 | +5.86 [+4.29, +7.49] | 21.4% | +1.26 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | DenoFlow_MC_Flow_MSE | frozen_clean/none/FBCCA | 70 | 59.75 | -0.96 | -1.84 [-2.95, -0.93] | 70.0% | -1.38 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | DenoFlow_MC_Flow_MSE | frozen_clean/none/SSVEPformer | 70 | 71.64 | -0.07 | +10.94 [+9.95, +11.98] | 0.0% | +8.54 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | DenoFlow_MC_Flow_MSE | noise_augmented/none/CNNFormer | 70 | 25.43 | -0.96 | +4.82 [+3.62, +6.09] | 25.7% | +0.57 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|broadband | DenoFlow_MC_ComplexSpec | frozen_clean/none/CNNFormer | 70 | 31.04 | -1.00 | +0.94 [-0.18, +1.98] | 40.0% | +1.11 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|broadband | DenoFlow_MC_ComplexSpec | frozen_clean/none/FBCCA | 70 | 59.75 | -1.14 | -1.27 [-2.15, -0.54] | 58.6% | -1.86 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|broadband | DenoFlow_MC_ComplexSpec | frozen_clean/none/SSVEPformer | 70 | 71.64 | -0.25 | +4.10 [+3.41, +4.81] | 4.3% | +8.39 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|broadband | DenoFlow_MC_ComplexSpec | noise_augmented/none/CNNFormer | 70 | 25.43 | -1.07 | +0.88 [+0.13, +1.62] | 32.9% | +0.43 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | DenoFlow_MC_ComplexSpec | frozen_clean/none/CNNFormer | 70 | 31.04 | -1.00 | +5.55 [+3.97, +7.15] | 22.9% | +1.11 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | DenoFlow_MC_ComplexSpec | frozen_clean/none/FBCCA | 70 | 59.75 | -1.14 | -1.78 [-2.90, -0.86] | 77.1% | -1.86 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | DenoFlow_MC_ComplexSpec | frozen_clean/none/SSVEPformer | 70 | 71.64 | -0.25 | +11.12 [+10.03, +12.25] | 0.0% | +8.39 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | DenoFlow_MC_ComplexSpec | noise_augmented/none/CNNFormer | 70 | 25.43 | -1.07 | +4.80 [+3.59, +6.07] | 24.3% | +0.43 | — | — | — | — | — |
| ssvep | ssvep_beta | bench2beta|broadband | BandRouteNet_TaskBlind | frozen_clean/none/CNNFormer | 70 | 31.04 | -3.29 | -1.91 [-3.00, -0.87] | 68.6% | -1.17 | — | — | — | 0.165 | 30.3 |
| ssvep | ssvep_beta | bench2beta|broadband | BandRouteNet_TaskBlind | frozen_clean/none/FBCCA | 70 | 59.75 | -1.18 | -2.91 [-3.53, -2.28] | 85.7% | -3.24 | — | — | — | 0.165 | 30.3 |
| ssvep | ssvep_beta | bench2beta|broadband | BandRouteNet_TaskBlind | frozen_clean/none/SSVEPformer | 70 | 71.64 | -0.39 | +1.26 [+0.77, +1.74] | 25.7% | +5.16 | — | — | — | 0.165 | 30.3 |
| ssvep | ssvep_beta | bench2beta|broadband | BandRouteNet_TaskBlind | noise_augmented/none/CNNFormer | 70 | 25.39 | -2.64 | -1.04 [-1.98, -0.15] | 58.6% | -0.88 | — | — | — | 0.165 | 30.3 |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | BandRouteNet_TaskBlind | frozen_clean/none/CNNFormer | 70 | 31.04 | -3.29 | +1.57 [+0.55, +2.57] | 35.7% | -1.17 | 0.522 | 0.559 | 0.209 | 0.165 | 30.3 |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | BandRouteNet_TaskBlind | frozen_clean/none/FBCCA | 70 | 59.75 | -1.18 | -4.62 [-5.37, -3.89] | 92.9% | -3.24 | 0.522 | 0.559 | 0.209 | 0.165 | 30.3 |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | BandRouteNet_TaskBlind | frozen_clean/none/SSVEPformer | 70 | 71.64 | -0.39 | +3.65 [+3.04, +4.26] | 8.6% | +5.16 | 0.522 | 0.559 | 0.209 | 0.165 | 30.3 |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | BandRouteNet_TaskBlind | noise_augmented/none/CNNFormer | 70 | 25.39 | -2.64 | +1.77 [+1.03, +2.54] | 35.7% | -0.88 | 0.522 | 0.559 | 0.209 | 0.165 | 30.3 |
| ssvep | ssvep_beta | bench2beta|broadband | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/CNNFormer | 70 | 31.04 | -5.79 | -4.48 [-6.28, -2.77] | 74.3% | -3.99 | — | — | — | 0.251 | 27.5 |
| ssvep | ssvep_beta | bench2beta|broadband | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/FBCCA | 70 | 59.75 | -2.46 | -4.42 [-5.27, -3.56] | 91.4% | -4.98 | — | — | — | 0.251 | 27.5 |
| ssvep | ssvep_beta | bench2beta|broadband | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/SSVEPformer | 70 | 71.64 | -0.57 | +0.95 [+0.32, +1.58] | 34.3% | +4.52 | — | — | — | 0.251 | 27.5 |
| ssvep | ssvep_beta | bench2beta|broadband | BandRouteNet_TaskBlind_ComplexSpec | noise_augmented/none/CNNFormer | 70 | 25.39 | -4.75 | -3.28 [-4.62, -2.03] | 75.7% | -3.81 | — | — | — | 0.251 | 27.5 |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/CNNFormer | 70 | 31.04 | -5.79 | -0.91 [-2.35, +0.46] | 60.0% | -3.99 | 0.503 | 0.568 | 0.298 | 0.251 | 27.5 |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/FBCCA | 70 | 59.75 | -2.46 | -6.87 [-7.81, -5.89] | 97.1% | -4.98 | 0.503 | 0.568 | 0.298 | 0.251 | 27.5 |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/SSVEPformer | 70 | 71.64 | -0.57 | +3.00 [+2.34, +3.67] | 17.1% | +4.52 | 0.503 | 0.568 | 0.298 | 0.251 | 27.5 |
| ssvep | ssvep_beta | bench2beta|inband_8_80 | BandRouteNet_TaskBlind_ComplexSpec | noise_augmented/none/CNNFormer | 70 | 25.39 | -4.75 | -0.31 [-1.27, +0.63] | 58.6% | -3.81 | 0.503 | 0.568 | 0.298 | 0.251 | 27.5 |
| ssvep | ssvep_bench | eegdn_zero_shot|broadband | BandRouteNet_EEGDN_Oracle | frozen_clean/none/CNNFormer | 35 | 67.14 | -2.29 | -4.33 [-6.25, -2.54] | 77.1% | — | — | — | — | 0.191 | — |
| ssvep | ssvep_bench | eegdn_zero_shot|broadband | BandRouteNet_EEGDN_Oracle | frozen_clean/none/FBCCA | 35 | 62.50 | -2.29 | -7.11 [-8.82, -5.39] | 91.4% | — | — | — | — | 0.191 | — |
| ssvep | ssvep_bench | eegdn_zero_shot|broadband | BandRouteNet_EEGDN_Oracle | frozen_clean/none/SSVEPformer | 35 | 81.07 | -0.36 | -2.42 [-4.23, -0.83] | 62.9% | — | — | — | — | 0.191 | — |
| ssvep | ssvep_bench | eegdn_zero_shot|broadband | BandRouteNet_EEGDN_Oracle | noise_augmented/none/CNNFormer | 35 | 63.71 | -3.07 | -5.37 [-7.27, -3.69] | 82.9% | — | — | — | — | 0.191 | — |
| ssvep | ssvep_bench | eegdn_zero_shot|inband_8_80 | BandRouteNet_EEGDN_Oracle | frozen_clean/none/CNNFormer | 35 | 67.14 | -2.29 | -1.46 [-3.12, +0.06] | 65.7% | — | 0.481 | 0.600 | 0.249 | 0.191 | — |
| ssvep | ssvep_bench | eegdn_zero_shot|inband_8_80 | BandRouteNet_EEGDN_Oracle | frozen_clean/none/FBCCA | 35 | 62.50 | -2.29 | -6.95 [-8.50, -5.41] | 94.3% | — | 0.481 | 0.600 | 0.249 | 0.191 | — |
| ssvep | ssvep_bench | eegdn_zero_shot|inband_8_80 | BandRouteNet_EEGDN_Oracle | frozen_clean/none/SSVEPformer | 35 | 81.07 | -0.36 | -1.60 [-3.21, -0.23] | 62.9% | — | 0.481 | 0.600 | 0.249 | 0.191 | — |
| ssvep | ssvep_bench | eegdn_zero_shot|inband_8_80 | BandRouteNet_EEGDN_Oracle | noise_augmented/none/CNNFormer | 35 | 63.71 | -3.07 | -2.64 [-4.16, -1.16] | 62.9% | — | 0.481 | 0.600 | 0.249 | 0.191 | — |
| sleep | mass_ss3 | sleepedf2mass | DenoFlow_1D_ComplexSpec | frozen_clean/none/AttnSleep | 5 | 68.95 | -3.19 | +12.21 [+7.63, +16.79] | 0.0% | -2.20 | — | — | — | — | — |
| sleep | mass_ss3 | sleepedf2mass | DenoFlow_1D_ComplexSpec | frozen_clean/none/DeepSleepNet | 5 | 77.47 | -4.50 | +17.82 [+12.56, +22.68] | 0.0% | +11.77 | — | — | — | — | — |
| sleep | mass_ss3 | sleepedf2mass | DenoFlow_1D_ComplexSpec | noise_augmented/none/AttnSleep | 5 | 69.15 | -2.01 | -3.46 [-6.53, -1.29] | 100.0% | -6.66 | — | — | — | — | — |
| sleep | mass_ss3 | sleepedf2mass | DenoFlow_1D_ComplexSpec | noise_augmented/none/DeepSleepNet | 5 | 77.18 | -2.79 | -1.73 [-7.78, +3.90] | 60.0% | -3.58 | — | — | — | — | — |
| sleep | mass_ss3 | sleepedf2mass | BandRouteNet_TaskBlind | frozen_clean/none/AttnSleep | 5 | 68.95 | -2.05 | +13.97 [+9.83, +18.84] | 0.0% | +3.00 | 0.493 | 0.575 | 0.256 | 0.321 | 22.2 |
| sleep | mass_ss3 | sleepedf2mass | BandRouteNet_TaskBlind | frozen_clean/none/DeepSleepNet | 5 | 77.47 | -2.75 | +20.13 [+16.76, +23.71] | 0.0% | +11.97 | 0.493 | 0.575 | 0.256 | 0.321 | 22.2 |
| sleep | mass_ss3 | sleepedf2mass | BandRouteNet_TaskBlind | noise_augmented/none/AttnSleep | 5 | 69.15 | -0.48 | -1.01 [-3.97, +0.92] | 40.0% | -2.52 | 0.493 | 0.575 | 0.256 | 0.321 | 22.2 |
| sleep | mass_ss3 | sleepedf2mass | BandRouteNet_TaskBlind | noise_augmented/none/DeepSleepNet | 5 | 77.18 | -1.91 | +1.74 [-2.95, +6.06] | 40.0% | -0.67 | 0.493 | 0.575 | 0.256 | 0.321 | 22.2 |
| sleep | mass_ss3 | sleepedf2mass | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/AttnSleep | 5 | 68.95 | -4.41 | +9.85 [+4.76, +14.93] | 0.0% | -7.95 | 0.489 | 0.577 | 0.297 | 0.349 | 27.3 |
| sleep | mass_ss3 | sleepedf2mass | BandRouteNet_TaskBlind_ComplexSpec | frozen_clean/none/DeepSleepNet | 5 | 77.47 | -4.74 | +18.07 [+12.88, +23.17] | 0.0% | +8.05 | 0.489 | 0.577 | 0.297 | 0.349 | 27.3 |
| sleep | mass_ss3 | sleepedf2mass | BandRouteNet_TaskBlind_ComplexSpec | noise_augmented/none/AttnSleep | 5 | 69.15 | -2.88 | -5.77 [-9.42, -3.11] | 100.0% | -11.92 | 0.489 | 0.577 | 0.297 | 0.349 | 27.3 |
| sleep | mass_ss3 | sleepedf2mass | BandRouteNet_TaskBlind_ComplexSpec | noise_augmented/none/DeepSleepNet | 5 | 77.18 | -3.48 | -1.82 [-8.08, +4.22] | 40.0% | -8.10 | 0.489 | 0.577 | 0.297 | 0.349 | 27.3 |
| sleep | sleepedf78 | mass2sleepedf | DenoFlow_1D_ComplexSpec | frozen_clean/none/AttnSleep | 5 | 66.44 | -9.45 | -1.01 [-4.21, +2.19] | 40.0% | -14.64 | — | — | — | — | — |
| sleep | sleepedf78 | mass2sleepedf | DenoFlow_1D_ComplexSpec | frozen_clean/none/DeepSleepNet | 5 | 77.51 | -14.93 | -2.34 [-7.77, +3.08] | 60.0% | -3.71 | — | — | — | — | — |
| sleep | sleepedf78 | mass2sleepedf | DenoFlow_1D_ComplexSpec | noise_augmented/none/AttnSleep | 5 | 68.08 | -12.21 | -12.05 [-14.96, -8.84] | 100.0% | -14.59 | — | — | — | — | — |
| sleep | sleepedf78 | mass2sleepedf | DenoFlow_1D_ComplexSpec | noise_augmented/none/DeepSleepNet | 5 | 77.49 | -14.88 | -15.57 [-19.11, -12.38] | 100.0% | -12.29 | — | — | — | — | — |
| sleep | sleepedf78 | mass2sleepedf | BandRouteNet_TaskBlind | frozen_clean/none/AttnSleep | 5 | 66.44 | -5.29 | +2.83 [-0.24, +5.32] | 20.0% | -12.21 | 0.483 | 0.569 | 0.321 | 0.389 | 22.9 |
| sleep | sleepedf78 | mass2sleepedf | BandRouteNet_TaskBlind | frozen_clean/none/DeepSleepNet | 5 | 77.52 | -7.57 | +8.37 [+4.42, +12.44] | 0.0% | +5.02 | 0.483 | 0.569 | 0.321 | 0.389 | 22.9 |
| sleep | sleepedf78 | mass2sleepedf | BandRouteNet_TaskBlind | noise_augmented/none/AttnSleep | 5 | 68.08 | -7.41 | -7.06 [-9.97, -3.48] | 100.0% | -10.03 | 0.483 | 0.569 | 0.321 | 0.389 | 22.9 |
| sleep | sleepedf78 | mass2sleepedf | BandRouteNet_TaskBlind | noise_augmented/none/DeepSleepNet | 5 | 77.49 | -8.97 | -6.31 [-8.32, -4.30] | 100.0% | -5.76 | 0.483 | 0.569 | 0.321 | 0.389 | 22.9 |
| sleep | mass_ss3 | eegdn_zero_shot | BandRouteNet_EEGDN_Oracle | frozen_clean/none/AttnSleep | 5 | 68.95 | -35.95 | -0.11 [-2.60, +2.28] | 40.0% | — | 0.445 | 0.605 | 0.500 | 0.787 | — |
| sleep | mass_ss3 | eegdn_zero_shot | BandRouteNet_EEGDN_Oracle | frozen_clean/none/DeepSleepNet | 5 | 77.47 | -60.93 | -2.80 [-6.96, +0.82] | 40.0% | — | 0.445 | 0.605 | 0.500 | 0.787 | — |
| sleep | mass_ss3 | eegdn_zero_shot | BandRouteNet_EEGDN_Oracle | noise_augmented/none/AttnSleep | 5 | 69.15 | -32.88 | -13.07 [-15.51, -10.62] | 100.0% | — | 0.445 | 0.605 | 0.500 | 0.787 | — |
| sleep | mass_ss3 | eegdn_zero_shot | BandRouteNet_EEGDN_Oracle | noise_augmented/none/DeepSleepNet | 5 | 77.18 | -48.00 | -17.55 [-22.98, -12.21] | 100.0% | — | 0.445 | 0.605 | 0.500 | 0.787 | — |
| emotion | DEAP | cross_subject_5fold | DenoFlow_MC_ComplexSpec | frozen_clean/ALL_4FAM | 20 | 57.80 | -2.02 | +5.32 [+3.35, +7.24] | 20.0% | +5.69 | 0.724 | 0.814 | 0.116 | 0.126 | 56.7 |
| emotion | DEAP | cross_subject_5fold | DenoFlow_MC_ComplexSpec | frozen_clean/TSception | 20 | 58.57 | -3.32 | +6.04 [+3.16, +8.92] | 25.0% | +5.71 | 0.724 | 0.814 | 0.116 | 0.126 | 56.7 |
| emotion | DEAP | cross_subject_5fold | DenoFlow_MC_ComplexSpec | frozen_clean/DeepConvNet | 20 | 57.02 | -0.72 | +4.60 [+2.83, +6.33] | 15.0% | +5.67 | 0.724 | 0.814 | 0.116 | 0.126 | 56.7 |
| emotion | DEAP | cross_subject_5fold | DenoFlow_MC_ComplexSpec | noise_augmented/ALL_4FAM | 20 | 53.63 | -1.06 | +3.31 [+1.69, +4.86] | 20.0% | +2.32 | 0.724 | 0.814 | 0.116 | 0.126 | 56.7 |
| emotion | DEAP | cross_subject_5fold | DenoFlow_MC_ComplexSpec | noise_augmented/TSception | 20 | 54.44 | -0.93 | +2.89 [+1.23, +4.58] | 15.0% | +1.57 | 0.724 | 0.814 | 0.116 | 0.126 | 56.7 |
| emotion | DEAP | cross_subject_5fold | DenoFlow_MC_ComplexSpec | noise_augmented/DeepConvNet | 20 | 52.82 | -1.19 | +3.73 [+1.92, +5.41] | 20.0% | +3.06 | 0.724 | 0.814 | 0.116 | 0.126 | 56.7 |
| emotion | DEAP | cross_subject_5fold | BandRouteNet_TaskBlind | frozen_clean/ALL_4FAM | 20 | 57.80 | +0.26 | +8.50 [+6.67, +10.28] | 0.0% | +10.24 | 0.762 | 0.835 | 0.086 | 0.079 | 699.6 |
| emotion | DEAP | cross_subject_5fold | BandRouteNet_TaskBlind | frozen_clean/TSception | 20 | 58.57 | +0.28 | +11.57 [+8.85, +14.38] | 0.0% | +13.18 | 0.762 | 0.835 | 0.086 | 0.079 | 699.6 |
| emotion | DEAP | cross_subject_5fold | BandRouteNet_TaskBlind | frozen_clean/DeepConvNet | 20 | 57.02 | +0.23 | +5.44 [+3.99, +6.85] | 5.0% | +7.30 | 0.762 | 0.835 | 0.086 | 0.079 | 699.6 |
| emotion | DEAP | cross_subject_5fold | BandRouteNet_TaskBlind | noise_augmented/ALL_4FAM | 20 | 53.63 | +0.12 | +5.05 [+3.22, +6.81] | 10.0% | +4.60 | 0.762 | 0.835 | 0.086 | 0.079 | 699.6 |
| emotion | DEAP | cross_subject_5fold | BandRouteNet_TaskBlind | noise_augmented/TSception | 20 | 54.44 | +0.13 | +5.37 [+3.33, +7.44] | 10.0% | +4.27 | 0.762 | 0.835 | 0.086 | 0.079 | 699.6 |
| emotion | DEAP | cross_subject_5fold | BandRouteNet_TaskBlind | noise_augmented/DeepConvNet | 20 | 52.82 | +0.12 | +4.72 [+2.90, +6.39] | 20.0% | +4.94 | 0.762 | 0.835 | 0.086 | 0.079 | 699.6 |

## Paired Unit-Level Wilcoxon & Bootstrap Comparisons

| Comparison | Scenario | Method A | Method B | N | Mean A | Mean B | Paired Diff (A-B) [95% CI] | Wilcoxon p |
|---|---|---|---|---:|---:|---:|---:|---:|
| DenoFlow_MC_vs_BandRouteNet_MSE | ssvep_beta2bench|CNNFormer|P1_inband | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind | 35 | +14.27 | +0.36 | +13.91 [+11.20, +16.84] | 2.910e-10 |
| Factorial_Loss_on_1D | ssvep_beta2bench|CNNFormer|P1_inband | BandRouteNet_TaskBlind_ComplexSpec | BandRouteNet_TaskBlind | 35 | -4.93 | +0.36 | -5.30 [-6.73, -3.96] | 7.103e-07 |
| Factorial_Spatial_under_CSpec | ssvep_beta2bench|CNNFormer|P1_inband | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind_ComplexSpec | 35 | +14.27 | -4.93 | +19.21 [+15.55, +23.21] | 1.746e-10 |
| DenoFlow_MC_vs_BandRouteNet_MSE | ssvep_beta2bench|SSVEPformer|P1_inband | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind | 35 | +9.85 | +1.05 | +8.80 [+6.51, +11.38] | 2.910e-10 |
| Factorial_Loss_on_1D | ssvep_beta2bench|SSVEPformer|P1_inband | BandRouteNet_TaskBlind_ComplexSpec | BandRouteNet_TaskBlind | 35 | -0.54 | +1.05 | -1.58 [-2.12, -1.02] | 7.053e-06 |
| Factorial_Spatial_under_CSpec | ssvep_beta2bench|SSVEPformer|P1_inband | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind_ComplexSpec | 35 | +9.85 | -0.54 | +10.38 [+8.01, +13.17] | 5.821e-11 |
| DenoFlow_MC_vs_BandRouteNet_MSE | ssvep_beta2bench|FBCCA|P1_inband | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind | 35 | -1.12 | -7.05 | +5.93 [+3.69, +8.34] | 1.774e-05 |
| Factorial_Loss_on_1D | ssvep_beta2bench|FBCCA|P1_inband | BandRouteNet_TaskBlind_ComplexSpec | BandRouteNet_TaskBlind | 35 | -10.19 | -7.05 | -3.14 [-4.22, -2.12] | 1.106e-06 |
| Factorial_Spatial_under_CSpec | ssvep_beta2bench|FBCCA|P1_inband | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind_ComplexSpec | 35 | -1.12 | -10.19 | +9.07 [+6.14, +12.11] | 5.779e-07 |
| DenoFlow_MC_vs_BandRouteNet_MSE | ssvep_bench2beta|CNNFormer|P1_inband | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind | 70 | +5.55 | +1.57 | +3.98 [+2.96, +5.07] | 9.639e-09 |
| Factorial_Loss_on_1D | ssvep_bench2beta|CNNFormer|P1_inband | BandRouteNet_TaskBlind_ComplexSpec | BandRouteNet_TaskBlind | 70 | -0.91 | +1.57 | -2.48 [-3.25, -1.72] | 5.149e-08 |
| Factorial_Spatial_under_CSpec | ssvep_bench2beta|CNNFormer|P1_inband | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind_ComplexSpec | 70 | +5.55 | -0.91 | +6.46 [+4.91, +8.07] | 1.012e-09 |
| DenoFlow_MC_vs_BandRouteNet_MSE | ssvep_bench2beta|SSVEPformer|P1_inband | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind | 70 | +11.12 | +3.65 | +7.48 [+6.59, +8.41] | 4.048e-13 |
| Factorial_Loss_on_1D | ssvep_bench2beta|SSVEPformer|P1_inband | BandRouteNet_TaskBlind_ComplexSpec | BandRouteNet_TaskBlind | 70 | +3.00 | +3.65 | -0.65 [-1.03, -0.25] | 1.905e-03 |
| Factorial_Spatial_under_CSpec | ssvep_bench2beta|SSVEPformer|P1_inband | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind_ComplexSpec | 70 | +11.12 | +3.00 | +8.12 [+7.13, +9.15] | 3.878e-13 |
| DenoFlow_MC_vs_BandRouteNet_MSE | ssvep_bench2beta|FBCCA|P1_inband | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind | 70 | -1.78 | -4.62 | +2.84 [+1.94, +3.67] | 3.788e-09 |
| Factorial_Loss_on_1D | ssvep_bench2beta|FBCCA|P1_inband | BandRouteNet_TaskBlind_ComplexSpec | BandRouteNet_TaskBlind | 70 | -6.87 | -4.62 | -2.25 [-2.72, -1.77] | 1.238e-10 |
| Factorial_Spatial_under_CSpec | ssvep_bench2beta|FBCCA|P1_inband | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind_ComplexSpec | 70 | -1.78 | -6.87 | +5.09 [+4.04, +6.12] | 8.085e-11 |
| DenoFlow_MC_vs_BandRouteNet_MSE | mi_bci|EEGNetRef|P1_all4 | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind | 9 | +10.81 | +8.25 | +2.56 [+1.34, +3.95] | 3.906e-03 |
| Factorial_Loss_on_1D | mi_bci|EEGNetRef|P1_all4 | BandRouteNet_TaskBlind_ComplexSpec | BandRouteNet_TaskBlind | 9 | +8.11 | +8.25 | -0.14 [-0.70, +0.38] | 8.203e-01 |
| Factorial_Spatial_under_CSpec | mi_bci|EEGNetRef|P1_all4 | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind_ComplexSpec | 9 | +10.81 | +8.11 | +2.70 [+1.27, +4.43] | 3.906e-03 |
| DenoFlow_MC_vs_BandRouteNet_MSE | mi_bci|EEGNetRef|P1_composite | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind | 9 | +13.88 | +8.72 | +5.16 [+2.38, +8.55] | 7.812e-03 |
| Factorial_Loss_on_1D | mi_bci|EEGNetRef|P1_composite | BandRouteNet_TaskBlind_ComplexSpec | BandRouteNet_TaskBlind | 9 | +8.49 | +8.72 | -0.23 [-1.04, +0.59] | 6.523e-01 |
| Factorial_Spatial_under_CSpec | mi_bci|EEGNetRef|P1_composite | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind_ComplexSpec | 9 | +13.88 | +8.49 | +5.39 [+2.33, +9.31] | 7.812e-03 |
| DenoFlow_MC_vs_BandRouteNet_MSE | mi_bci|IFNet|P1_all4 | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind | 9 | +7.34 | +3.63 | +3.71 [+2.00, +5.57] | 3.906e-03 |
| Factorial_Loss_on_1D | mi_bci|IFNet|P1_all4 | BandRouteNet_TaskBlind_ComplexSpec | BandRouteNet_TaskBlind | 9 | +2.89 | +3.63 | -0.74 [-2.11, +0.20] | 3.594e-01 |
| Factorial_Spatial_under_CSpec | mi_bci|IFNet|P1_all4 | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind_ComplexSpec | 9 | +7.34 | +2.89 | +4.45 [+2.68, +6.21] | 3.906e-03 |
| DenoFlow_MC_vs_BandRouteNet_MSE | mi_bci|IFNet|P1_composite | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind | 9 | +12.23 | +7.51 | +4.72 [+3.55, +5.93] | 3.906e-03 |
| Factorial_Loss_on_1D | mi_bci|IFNet|P1_composite | BandRouteNet_TaskBlind_ComplexSpec | BandRouteNet_TaskBlind | 9 | +6.43 | +7.51 | -1.08 [-1.70, -0.49] | 1.172e-02 |
| Factorial_Spatial_under_CSpec | mi_bci|IFNet|P1_composite | DenoFlow_MC_ComplexSpec | BandRouteNet_TaskBlind_ComplexSpec | 9 | +12.23 | +6.43 | +5.80 [+4.73, +6.78] | 3.906e-03 |
| BandRouteNet_MSE_vs_DenoFlow_1D | sleep_edf2mass|AttnSleep|P1_all4 | BandRouteNet_TaskBlind | DenoFlow_1D_ComplexSpec | 5 | +13.97 | +12.21 | +1.76 [+0.43, +3.08] | N<6_floor |
| Factorial_Loss_on_1D | sleep_edf2mass|AttnSleep|P1_all4 | BandRouteNet_TaskBlind_ComplexSpec | BandRouteNet_TaskBlind | 5 | +9.85 | +13.97 | -4.13 [-6.51, -1.74] | N<6_floor |
| BandRouteNet_MSE_vs_DenoFlow_1D | sleep_edf2mass|DeepSleepNet|P1_all4 | BandRouteNet_TaskBlind | DenoFlow_1D_ComplexSpec | 5 | +20.13 | +17.82 | +2.31 [+0.76, +4.20] | N<6_floor |
| Factorial_Loss_on_1D | sleep_edf2mass|DeepSleepNet|P1_all4 | BandRouteNet_TaskBlind_ComplexSpec | BandRouteNet_TaskBlind | 5 | +18.07 | +20.13 | -2.06 [-4.11, -0.12] | N<6_floor |
| BandRouteNet_MSE_vs_DenoFlow_1D | sleep_mass2edf78|AttnSleep|P1_all4 | BandRouteNet_TaskBlind | DenoFlow_1D_ComplexSpec | 5 | +2.83 | -1.01 | +3.83 [+2.20, +5.93] | N<6_floor |
| BandRouteNet_MSE_vs_DenoFlow_1D | sleep_mass2edf78|DeepSleepNet|P1_all4 | BandRouteNet_TaskBlind | DenoFlow_1D_ComplexSpec | 5 | +8.37 | -2.34 | +10.71 [+7.76, +13.85] | N<6_floor |
| BandRouteNet_MSE_vs_DenoFlow_MC | deap_5fold|ALL_4FAM|P1_all4 | BandRouteNet_TaskBlind | DenoFlow_MC_ComplexSpec | 20 | +8.50 | +5.32 | +3.18 [+1.63, +4.81] | 3.223e-04 |
| BandRouteNet_MSE_vs_DenoFlow_MC | deap_5fold|ALL_4FAM|P1_composite | BandRouteNet_TaskBlind | DenoFlow_MC_ComplexSpec | 20 | +10.24 | +5.69 | +4.55 [+2.50, +6.74] | 5.856e-04 |
