# MTB-EEG v1.2 Phase 6 Leaderboard: Robustness, Stream Utility & Montage-Agnostic Generalization

All gains and clean deltas are in **percentage points (pp)** across frozen task decoders (`P1`, plus `P2` on DEAP).
- **`stream_gain_pp`**: Expected net continuous-stream utility (`50% Clean + 25% Mild +5dB + 25% Severe -5dB Composite`; `70/15/15` for overnight PSG).
- **`burst_25pct_gain_pp`**: Non-stationary localized artifact burst (`25%` duty cycle at `-5 dB`, `75%` pristine EEG).
- **`badch_pop_gain_pp`**: Single-electrode hardware impedance pop (`8x` RMS spike + `1/f` drift) superimposed on `0 dB` EMG.

| Suite | N | Method | Clean Δ | Mild +5dB | Core-3 Gain | Comp Gain | Burst-25% | BadCh-Pop | Stream Gain | Latency (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SSVEP_Bench35_1p0s_P1` | 35 | `ASR` | +0.02 | +1.21 | +5.02 | -2.99 | -3.38 | +4.48 | **-0.16** | 1.15 |
| `SSVEP_Bench35_1p0s_P1` | 35 | `EEGDnet_Oracle` | -14.55 | -12.02 | -11.15 | -11.59 | -12.90 | +15.95 | **-12.71** | 0.85 |
| `SSVEP_Bench35_1p0s_P1` | 35 | `EEGDnet_Oracle+SafeGate` | -2.83 | -2.54 | -3.73 | -2.35 | -2.24 | +38.62 | **-2.52** | 3.36 |
| `SSVEP_Bench35_1p0s_P1` | 35 | `BandRouteNet_TaskBlind` | -5.43 | -4.29 | -1.88 | -2.11 | -3.60 | +0.48 | **-3.71** | 31.17 |
| `SSVEP_Bench35_1p0s_P1` | 35 | `BandRouteNet_TaskBlind+SafeGate` | -1.29 | -0.36 | +0.76 | +0.90 | +0.10 | +41.38 | **-0.01** | 33.69 |
| `SSVEP_Bench35_1p0s_P1` | 35 | `DenoFlow_MC` | -0.33 | +2.57 | +7.67 | +3.36 | +2.00 | +2.90 | **+2.29** | 5.59 |
| `SSVEP_Bench35_1p0s_P1` | 35 | `DenoFlow_MC+SafeGate` | -0.24 | +2.18 | +7.05 | +3.77 | +2.19 | +43.64 | **+2.28** | 8.11 |
| `SSVEP_Bench35_1p0s_P1` | 35 | `SpatialBandFlow` | -6.14 | -4.35 | -0.28 | -2.27 | -3.95 | +5.05 | **-3.87** | 12.49 |
| `SSVEP_Bench35_1p0s_P1` | 35 | `SpatialBandFlow+SafeGate` | -1.69 | -0.05 | +2.55 | +1.44 | -0.17 | +42.19 | **+0.27** | 14.98 |
| `SSVEP_Bench35_0p5s_HighITR` | 35 | `ASR` | -0.21 | +1.04 | +0.80 | +0.21 | -0.07 | +1.93 | **+0.12** | 1.15 |
| `SSVEP_Bench35_0p5s_HighITR` | 35 | `EEGDnet_Oracle` | -12.07 | -10.32 | -10.33 | -11.86 | -12.57 | +4.71 | **-11.42** | 0.85 |
| `SSVEP_Bench35_0p5s_HighITR` | 35 | `EEGDnet_Oracle+SafeGate` | -0.71 | -1.66 | -3.95 | -4.31 | -2.21 | +12.43 | **-2.13** | 3.36 |
| `SSVEP_Bench35_0p5s_HighITR` | 35 | `BandRouteNet_TaskBlind` | -4.71 | -4.86 | -4.80 | -6.21 | -5.07 | +0.36 | **-5.05** | 31.17 |
| `SSVEP_Bench35_0p5s_HighITR` | 35 | `BandRouteNet_TaskBlind+SafeGate` | -0.43 | -1.05 | -2.27 | -2.19 | -1.07 | +13.71 | **-1.08** | 33.69 |
| `SSVEP_Bench35_0p5s_HighITR` | 35 | `DenoFlow_MC` | -2.64 | -1.46 | -1.32 | -2.38 | -3.07 | -0.21 | **-2.13** | 5.59 |
| `SSVEP_Bench35_0p5s_HighITR` | 35 | `DenoFlow_MC+SafeGate` | -0.64 | -0.54 | -0.90 | -0.93 | -1.36 | +15.43 | **-0.58** | 8.11 |
| `SSVEP_Bench35_0p5s_HighITR` | 35 | `SpatialBandFlow` | -4.36 | -3.43 | -4.21 | -4.98 | -4.79 | +0.86 | **-4.50** | 12.49 |
| `SSVEP_Bench35_0p5s_HighITR` | 35 | `SpatialBandFlow+SafeGate` | -0.21 | -1.11 | -2.21 | -2.45 | -1.21 | +13.57 | **-1.04** | 14.98 |
| `SSVEP_BETA70_1p0s_P1` | 70 | `ASR` | +0.08 | +0.53 | +3.50 | -1.24 | -2.05 | +3.52 | **+0.44** | 0.94 |
| `SSVEP_BETA70_1p0s_P1` | 70 | `EEGDnet_Oracle` | -14.36 | -12.18 | -11.33 | -12.16 | -13.12 | +9.93 | **-12.72** | 1.05 |
| `SSVEP_BETA70_1p0s_P1` | 70 | `EEGDnet_Oracle+SafeGate` | -0.58 | -2.41 | -4.15 | -2.17 | -1.65 | +24.74 | **-1.40** | 2.73 |
| `SSVEP_BETA70_1p0s_P1` | 70 | `BandRouteNet_TaskBlind` | -1.63 | -1.42 | +0.20 | +0.25 | -0.70 | +5.05 | **-0.56** | 21.67 |
| `SSVEP_BETA70_1p0s_P1` | 70 | `BandRouteNet_TaskBlind+SafeGate` | +0.26 | -0.01 | +1.17 | +1.59 | +0.99 | +28.63 | **+1.03** | 23.68 |
| `SSVEP_BETA70_1p0s_P1` | 70 | `DenoFlow_MC` | -0.80 | +1.32 | +4.96 | +2.53 | +1.18 | +1.13 | **+1.42** | 3.66 |
| `SSVEP_BETA70_1p0s_P1` | 70 | `DenoFlow_MC+SafeGate` | +0.35 | +1.81 | +5.05 | +3.02 | +1.81 | +29.80 | **+2.15** | 5.43 |
| `SSVEP_BETA70_1p0s_P1` | 70 | `SpatialBandFlow` | -0.38 | +0.05 | +2.26 | +2.29 | +1.20 | +26.75 | **+1.04** | 7.75 |
| `SSVEP_BETA70_1p0s_P1` | 70 | `SpatialBandFlow+SafeGate` | +0.36 | +0.95 | +2.75 | +2.60 | +1.57 | +30.32 | **+1.67** | 9.60 |
| `SSVEP_BETA70_0p5s_HighITR` | 70 | `ASR` | -0.25 | +0.35 | +0.20 | -0.05 | -0.89 | +2.39 | **-0.00** | 0.94 |
| `SSVEP_BETA70_0p5s_HighITR` | 70 | `EEGDnet_Oracle` | -12.43 | -10.79 | -10.94 | -11.55 | -11.21 | +4.29 | **-11.82** | 1.05 |
| `SSVEP_BETA70_0p5s_HighITR` | 70 | `EEGDnet_Oracle+SafeGate` | -1.14 | -2.13 | -4.54 | -3.11 | -2.79 | +13.18 | **-2.45** | 2.73 |
| `SSVEP_BETA70_0p5s_HighITR` | 70 | `BandRouteNet_TaskBlind` | -0.46 | -1.15 | -1.88 | -2.20 | -1.32 | +0.36 | **-1.36** | 21.67 |
| `SSVEP_BETA70_0p5s_HighITR` | 70 | `BandRouteNet_TaskBlind+SafeGate` | -0.04 | -0.62 | -1.51 | -1.26 | -0.68 | +15.61 | **-0.74** | 23.68 |
| `SSVEP_BETA70_0p5s_HighITR` | 70 | `DenoFlow_MC` | -0.96 | -0.88 | -1.21 | -1.52 | -2.00 | -0.96 | **-1.28** | 3.66 |
| `SSVEP_BETA70_0p5s_HighITR` | 70 | `DenoFlow_MC+SafeGate` | -0.04 | -0.37 | -0.79 | -0.96 | -0.79 | +15.82 | **-0.57** | 5.43 |
| `SSVEP_BETA70_0p5s_HighITR` | 70 | `SpatialBandFlow` | -0.18 | -1.33 | -2.12 | -1.71 | -1.04 | +12.96 | **-1.19** | 7.75 |
| `SSVEP_BETA70_0p5s_HighITR` | 70 | `SpatialBandFlow+SafeGate` | -0.07 | -0.52 | -1.52 | -1.08 | -0.71 | +15.96 | **-0.63** | 9.60 |
| `MI_BCIC2a_9Subj_P1` | 9 | `ASR` | +0.08 | +2.52 | +5.61 | +6.68 | +5.92 | +4.59 | **+3.01** | 2.47 |
| `MI_BCIC2a_9Subj_P1` | 9 | `EEGDnet_Oracle` | -2.45 | +2.28 | +5.56 | +4.75 | +6.31 | +0.23 | **+0.51** | 1.08 |
| `MI_BCIC2a_9Subj_P1` | 9 | `EEGDnet_Oracle+SafeGate` | -0.17 | +1.98 | +4.15 | +2.78 | +6.37 | +19.25 | **+1.15** | 5.94 |
| `MI_BCIC2a_9Subj_P1` | 9 | `BandRouteNet_TaskBlind` | -0.66 | +2.94 | +5.94 | +8.11 | +8.76 | +11.77 | **+3.16** | 52.95 |
| `MI_BCIC2a_9Subj_P1` | 9 | `BandRouteNet_TaskBlind+SafeGate` | -0.14 | +1.91 | +4.55 | +6.02 | +8.74 | +24.44 | **+2.56** | 56.63 |
| `MI_BCIC2a_9Subj_P1` | 9 | `DenoFlow_MC` | -1.22 | +4.65 | +9.07 | +13.05 | +11.94 | +8.01 | **+4.72** | 11.20 |
| `MI_BCIC2a_9Subj_P1` | 9 | `DenoFlow_MC+SafeGate` | -0.17 | +2.99 | +6.78 | +8.43 | +10.73 | +25.68 | **+3.61** | 15.51 |
| `MI_BCIC2a_9Subj_P1` | 9 | `SpatialBandFlow` | -2.33 | +4.59 | +9.91 | +14.02 | +12.31 | +21.57 | **+4.60** | 14.94 |
| `MI_BCIC2a_9Subj_P1` | 9 | `SpatialBandFlow+SafeGate` | -0.31 | +3.09 | +7.37 | +9.61 | +11.73 | +26.35 | **+4.11** | 19.43 |
| `MI_BCIC2a_9Subj_P2_NA` | 9 | `ASR` | +0.17 | +0.96 | +3.76 | +3.86 | +3.20 | +3.28 | **+2.37** | 2.47 |
| `MI_BCIC2a_9Subj_P2_NA` | 9 | `EEGDnet_Oracle` | -2.03 | -0.27 | +2.90 | +2.48 | +2.68 | +0.71 | **-0.00** | 1.08 |
| `MI_BCIC2a_9Subj_P2_NA` | 9 | `EEGDnet_Oracle+SafeGate` | +0.14 | +0.85 | +2.74 | +2.76 | +3.95 | +15.70 | **+1.42** | 5.94 |
| `MI_BCIC2a_9Subj_P2_NA` | 9 | `BandRouteNet_TaskBlind` | -0.37 | +0.94 | +3.85 | +5.09 | +3.84 | +10.78 | **+2.17** | 52.95 |
| `MI_BCIC2a_9Subj_P2_NA` | 9 | `BandRouteNet_TaskBlind+SafeGate` | -0.02 | +0.90 | +3.34 | +4.68 | +4.55 | +18.61 | **+2.20** | 56.63 |
| `MI_BCIC2a_9Subj_P2_NA` | 9 | `DenoFlow_MC` | -0.37 | +2.20 | +6.17 | +8.13 | +6.62 | +8.53 | **+3.63** | 11.20 |
| `MI_BCIC2a_9Subj_P2_NA` | 9 | `DenoFlow_MC+SafeGate` | -0.17 | +1.73 | +5.01 | +6.74 | +6.06 | +19.62 | **+3.21** | 15.51 |
| `MI_BCIC2a_9Subj_P2_NA` | 9 | `SpatialBandFlow` | -0.64 | +1.86 | +6.29 | +7.73 | +5.83 | +17.07 | **+3.38** | 14.94 |
| `MI_BCIC2a_9Subj_P2_NA` | 9 | `SpatialBandFlow+SafeGate` | -0.06 | +1.48 | +5.28 | +6.99 | +6.44 | +20.14 | **+3.35** | 19.43 |
| `MI_OpenBMI_54Subj_P1` | 54 | `BandpassNotch` | +0.00 | +0.55 | +0.80 | +1.25 | +1.07 | +1.19 | **+0.49** | 1.21 |
| `MI_OpenBMI_54Subj_P1` | 54 | `ASR` | +0.03 | -0.09 | +0.84 | +0.54 | +0.23 | +2.36 | **+0.49** | 1.84 |
| `MI_OpenBMI_54Subj_P1` | 54 | `EEGDnet_Oracle` | -0.09 | +0.77 | +1.59 | +1.15 | +1.14 | +0.45 | **+0.50** | 1.26 |
| `MI_OpenBMI_54Subj_P1` | 54 | `EEGDnet_Oracle+SafeGate` | +0.03 | +0.55 | +1.13 | +1.12 | +1.52 | +6.67 | **+0.49** | 4.59 |
| `MI_OpenBMI_54Subj_P1` | 54 | `BandRouteNet_ZeroShot_BCIC2a` | +0.04 | +0.80 | +1.81 | +2.93 | +2.75 | +3.89 | **+1.33** | 53.31 |
| `MI_OpenBMI_54Subj_P1` | 54 | `BandRouteNet_ZeroShot+SafeGate` | +0.10 | +0.75 | +1.51 | +2.48 | +3.02 | +9.19 | **+1.20** | 57.11 |
| `MI_OpenBMI_54Subj_P1` | 54 | `SpatialBandFlow_ZeroShot_BCIC2a` | -0.44 | +1.00 | +2.66 | +3.82 | +3.33 | +7.85 | **+1.52** | 15.48 |
| `MI_OpenBMI_54Subj_P1` | 54 | `SpatialBandFlow_ZeroShot+SafeGate` | +0.24 | +0.95 | +2.27 | +3.46 | +3.11 | +9.68 | **+1.69** | 19.08 |
| `MI_OpenBMI_54Subj_P1` | 54 | `SpatialBandFlow_OpenBMI_CV` | +0.23 | +1.51 | +3.17 | +4.14 | +3.47 | +7.41 | **+2.06** | 13.69 |
| `MI_OpenBMI_54Subj_P1` | 54 | `SpatialBandFlow_OpenBMI_CV+SafeGate` | +0.30 | +1.11 | +2.48 | +3.40 | +3.40 | +9.86 | **+1.77** | 17.15 |
| `MI_OpenBMI_54Subj_P2_NA` | 54 | `BandpassNotch` | -0.29 | +0.00 | +0.21 | +0.76 | +0.31 | +1.13 | **+0.08** | 1.21 |
| `MI_OpenBMI_54Subj_P2_NA` | 54 | `ASR` | -0.17 | -0.48 | +0.15 | -0.45 | -0.56 | +1.80 | **-0.01** | 1.84 |
| `MI_OpenBMI_54Subj_P2_NA` | 54 | `EEGDnet_Oracle` | -0.66 | -0.36 | +0.41 | +0.28 | +0.04 | +0.30 | **-0.19** | 1.26 |
| `MI_OpenBMI_54Subj_P2_NA` | 54 | `EEGDnet_Oracle+SafeGate` | -0.40 | -0.13 | +0.43 | +0.27 | +0.45 | +6.02 | **-0.02** | 4.59 |
| `MI_OpenBMI_54Subj_P2_NA` | 54 | `BandRouteNet_ZeroShot_BCIC2a` | -0.79 | -0.30 | +0.47 | +1.31 | +0.66 | +2.88 | **+0.21** | 53.31 |
| `MI_OpenBMI_54Subj_P2_NA` | 54 | `BandRouteNet_ZeroShot+SafeGate` | -0.55 | -0.01 | +0.66 | +1.45 | +0.86 | +7.57 | **+0.41** | 57.11 |
| `MI_OpenBMI_54Subj_P2_NA` | 54 | `SpatialBandFlow_ZeroShot_BCIC2a` | -1.03 | +0.02 | +1.15 | +2.21 | +1.03 | +6.03 | **+0.55** | 15.48 |
| `MI_OpenBMI_54Subj_P2_NA` | 54 | `SpatialBandFlow_ZeroShot+SafeGate` | -0.50 | +0.11 | +1.25 | +2.15 | +1.31 | +8.35 | **+0.77** | 19.08 |
| `MI_OpenBMI_54Subj_P2_NA` | 54 | `SpatialBandFlow_OpenBMI_CV` | -0.42 | +0.39 | +1.50 | +2.09 | +1.32 | +5.71 | **+0.81** | 13.69 |
| `MI_OpenBMI_54Subj_P2_NA` | 54 | `SpatialBandFlow_OpenBMI_CV+SafeGate` | -0.23 | +0.37 | +1.38 | +2.14 | +1.36 | +8.46 | **+0.91** | 17.15 |
| `Sleep_MASS_SS3_5Fold_P1` | 5 | `BandRouteNet_EEGDN_Oracle` | -48.44 | -17.91 | -1.58 | -32.64 | -43.11 | N/A (1-ch) | **-39.37** | 20.17 |
| `Sleep_MASS_SS3_5Fold_P1` | 5 | `BandRouteNet_EEGDN_Oracle+SafeGate` | -18.68 | -4.73 | +9.85 | -14.20 | -15.86 | N/A (1-ch) | **-15.05** | 21.64 |
| `Sleep_MASS_SS3_5Fold_P1` | 5 | `DenoFlow_1D` | -3.84 | +2.83 | +14.85 | +4.46 | +0.81 | N/A (1-ch) | **-0.40** | 12.46 |
| `Sleep_MASS_SS3_5Fold_P1` | 5 | `DenoFlow_1D+SafeGate` | -2.77 | +3.79 | +15.29 | +5.62 | +2.00 | N/A (1-ch) | **+0.73** | 13.67 |
| `Sleep_MASS_SS3_5Fold_P1` | 5 | `BandRouteNet_TaskBlind` | -2.40 | +4.51 | +16.84 | +7.12 | +2.71 | N/A (1-ch) | **+1.46** | 20.91 |
| `Sleep_MASS_SS3_5Fold_P1` | 5 | `BandRouteNet_TaskBlind+SafeGate` | -1.87 | +4.57 | +16.42 | +7.13 | +2.97 | N/A (1-ch) | **+1.83** | 22.08 |
| `Sleep_MASS_SS3_5Fold_P1` | 5 | `SpatialBandFlow_1D` | -2.88 | +3.76 | +15.74 | +4.36 | +1.27 | N/A (1-ch) | **+0.36** | 7.70 |
| `Sleep_MASS_SS3_5Fold_P1` | 5 | `SpatialBandFlow_1D+SafeGate` | -2.19 | +3.99 | +15.44 | +5.33 | +1.85 | N/A (1-ch) | **+1.07** | 8.85 |
| `Sleep_EDF78_5Fold_P1` | 5 | `BandRouteNet_EEGDN_Oracle` | -31.61 | -15.92 | -3.79 | -16.87 | -22.77 | N/A (1-ch) | **-24.86** | 20.08 |
| `Sleep_EDF78_5Fold_P1` | 5 | `BandRouteNet_EEGDN_Oracle+SafeGate` | -14.34 | -5.69 | +5.67 | -6.70 | -7.24 | N/A (1-ch) | **-9.92** | 21.62 |
| `Sleep_EDF78_5Fold_P1` | 5 | `DenoFlow_1D` | -13.35 | -10.31 | -3.08 | -10.26 | -11.02 | N/A (1-ch) | **-10.33** | 11.93 |
| `Sleep_EDF78_5Fold_P1` | 5 | `DenoFlow_1D+SafeGate` | -5.51 | -1.75 | +5.07 | -2.62 | -2.32 | N/A (1-ch) | **-2.69** | 13.43 |
| `Sleep_EDF78_5Fold_P1` | 5 | `BandRouteNet_TaskBlind` | -6.90 | -2.93 | +5.02 | -4.28 | -3.84 | N/A (1-ch) | **-4.10** | 20.90 |
| `Sleep_EDF78_5Fold_P1` | 5 | `BandRouteNet_TaskBlind+SafeGate` | -3.32 | +0.50 | +8.02 | -0.13 | +0.07 | N/A (1-ch) | **-0.49** | 22.27 |
| `Sleep_EDF78_5Fold_P1` | 5 | `SpatialBandFlow_1D` | -12.17 | -7.71 | +0.11 | -8.18 | -8.82 | N/A (1-ch) | **-8.82** | 7.41 |
| `Sleep_EDF78_5Fold_P1` | 5 | `SpatialBandFlow_1D+SafeGate` | -4.82 | -0.48 | +6.89 | -1.47 | -1.43 | N/A (1-ch) | **-1.91** | 8.64 |
| `Emotion_DEAP_20Subj_P1` | 20 | `DenoFlow_MC` | -2.02 | +3.64 | +5.32 | +5.69 | +2.85 | +1.80 | **+1.74** | 84.12 |
| `Emotion_DEAP_20Subj_P1` | 20 | `DenoFlow_MC+SafeGate` | -2.99 | +3.28 | +4.64 | +5.79 | +2.74 | +7.31 | **+1.14** | 176.06 |
| `Emotion_DEAP_20Subj_P1` | 20 | `BandRouteNet_TaskBlind` | +0.25 | +6.87 | +8.50 | +10.24 | +5.77 | +9.43 | **+4.84** | 566.55 |
| `Emotion_DEAP_20Subj_P1` | 20 | `BandRouteNet_TaskBlind+SafeGate` | -1.47 | +6.23 | +7.34 | +10.03 | +5.63 | +9.49 | **+3.71** | 713.60 |
| `Emotion_DEAP_20Subj_P1` | 20 | `SpatialBandFlow` | +0.05 | +6.91 | +8.96 | +10.64 | +5.75 | +10.35 | **+4.90** | 208.67 |
| `Emotion_DEAP_20Subj_P1` | 20 | `SpatialBandFlow+SafeGate` | -1.49 | +6.24 | +7.61 | +10.32 | +5.52 | +9.99 | **+3.90** | 295.36 |
| `Emotion_DEAP_20Subj_P2_NA` | 20 | `DenoFlow_MC` | -1.06 | +1.84 | +3.31 | +2.32 | +0.75 | +2.75 | **+0.87** | 84.12 |
| `Emotion_DEAP_20Subj_P2_NA` | 20 | `DenoFlow_MC+SafeGate` | -1.52 | +2.31 | +3.51 | +2.79 | +1.11 | +6.48 | **+0.85** | 176.06 |
| `Emotion_DEAP_20Subj_P2_NA` | 20 | `BandRouteNet_TaskBlind` | +0.13 | +3.53 | +5.05 | +4.60 | +1.85 | +7.11 | **+2.46** | 566.55 |
| `Emotion_DEAP_20Subj_P2_NA` | 20 | `BandRouteNet_TaskBlind+SafeGate` | -0.89 | +3.73 | +4.77 | +5.07 | +2.11 | +8.33 | **+2.07** | 713.60 |
| `Emotion_DEAP_20Subj_P2_NA` | 20 | `SpatialBandFlow` | +0.09 | +3.48 | +5.18 | +4.90 | +1.76 | +7.47 | **+2.52** | 208.67 |
| `Emotion_DEAP_20Subj_P2_NA` | 20 | `SpatialBandFlow+SafeGate` | -0.85 | +3.63 | +4.92 | +5.19 | +1.92 | +8.40 | **+2.21** | 295.36 |
