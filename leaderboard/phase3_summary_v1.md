# MTB-EEG Phase 3 Summary: SSVEP Mechanism, DenoFlow Ablation & Cross-Task Cure

## 1. SSVEP DenoFlow Ablation Ladder & Within-Subject Bridge (P1 Frozen Decoders)

| Dataset | Protocol | Method | SNR Mode | Artifact Group | Decoder | Clean (%) | ΔClean (pp) | Denoised (%) | Gain vs Noisy (pp) |
|---|---|---|---|---|---|---:|---:|---:|---:|
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | broadband | all4 | CNNFormer | 31.04 | -1.82 | 26.85 | +0.49 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | broadband | all4 | FBCCA | 59.75 | -0.89 | 54.72 | -2.94 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | broadband | all4 | SSVEPformer | 71.64 | -0.29 | 66.66 | +2.13 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | broadband | inband_EMG_ECG | CNNFormer | 31.04 | -1.82 | 25.84 | +2.75 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | broadband | inband_EMG_ECG | FBCCA | 59.75 | -0.89 | 52.37 | -4.79 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | broadband | inband_EMG_ECG | SSVEPformer | 71.64 | -0.29 | 64.21 | +4.72 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | composite | all | CNNFormer | 31.04 | -1.82 | 27.01 | +0.49 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | composite | all | FBCCA | 59.75 | -0.89 | 53.21 | -3.32 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | composite | all | SSVEPformer | 71.64 | -0.29 | 66.30 | +5.34 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | inband_8_80 | all4 | CNNFormer | 31.04 | -1.82 | 22.93 | +4.15 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | inband_8_80 | all4 | FBCCA | 59.75 | -0.89 | 51.49 | -4.97 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | inband_8_80 | all4 | SSVEPformer | 71.64 | -0.29 | 59.53 | +5.32 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | inband_8_80 | inband_EMG_ECG | CNNFormer | 31.04 | -1.82 | 25.30 | +4.52 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | inband_8_80 | inband_EMG_ECG | FBCCA | 59.75 | -0.89 | 51.76 | -5.25 |
| ssvep_beta | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | inband_8_80 | inband_EMG_ECG | SSVEPformer | 71.64 | -0.29 | 63.41 | +6.28 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | broadband | all4 | CNNFormer | 31.04 | -0.64 | 28.56 | +2.19 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | broadband | all4 | FBCCA | 59.75 | -0.96 | 56.39 | -1.27 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | broadband | all4 | SSVEPformer | 71.64 | -0.07 | 69.96 | +5.44 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | broadband | inband_EMG_ECG | CNNFormer | 31.04 | -0.64 | 28.09 | +5.01 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | broadband | inband_EMG_ECG | FBCCA | 59.75 | -0.96 | 55.47 | -1.68 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | broadband | inband_EMG_ECG | SSVEPformer | 71.64 | -0.07 | 69.56 | +10.07 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | composite | all | CNNFormer | 31.04 | -0.64 | 27.79 | +1.26 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | composite | all | FBCCA | 59.75 | -0.96 | 55.16 | -1.38 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | composite | all | SSVEPformer | 71.64 | -0.07 | 69.49 | +8.54 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | inband_8_80 | all4 | CNNFormer | 31.04 | -0.64 | 26.60 | +7.83 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | inband_8_80 | all4 | FBCCA | 59.75 | -0.96 | 54.01 | -2.46 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | inband_8_80 | all4 | SSVEPformer | 71.64 | -0.07 | 68.18 | +13.97 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | inband_8_80 | inband_EMG_ECG | CNNFormer | 31.04 | -0.64 | 27.71 | +6.93 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | inband_8_80 | inband_EMG_ECG | FBCCA | 59.75 | -0.96 | 54.92 | -2.08 |
| ssvep_beta | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | inband_8_80 | inband_EMG_ECG | SSVEPformer | 71.64 | -0.07 | 69.26 | +12.12 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | broadband | all4 | CNNFormer | 31.04 | -1.00 | 28.32 | +1.95 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | broadband | all4 | FBCCA | 59.75 | -1.14 | 56.23 | -1.43 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | broadband | all4 | SSVEPformer | 71.64 | -0.25 | 70.01 | +5.49 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | broadband | inband_EMG_ECG | CNNFormer | 31.04 | -1.00 | 27.73 | +4.65 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | broadband | inband_EMG_ECG | FBCCA | 59.75 | -1.14 | 55.13 | -2.02 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | broadband | inband_EMG_ECG | SSVEPformer | 71.64 | -0.25 | 69.73 | +10.24 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | composite | all | CNNFormer | 31.04 | -1.00 | 27.63 | +1.11 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | composite | all | FBCCA | 59.75 | -1.14 | 54.68 | -1.86 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | composite | all | SSVEPformer | 71.64 | -0.25 | 69.34 | +8.39 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | inband_8_80 | all4 | CNNFormer | 31.04 | -1.00 | 26.32 | +7.55 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | inband_8_80 | all4 | FBCCA | 59.75 | -1.14 | 54.34 | -2.13 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | inband_8_80 | all4 | SSVEPformer | 71.64 | -0.25 | 68.45 | +14.25 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | inband_8_80 | inband_EMG_ECG | CNNFormer | 31.04 | -1.00 | 27.29 | +6.50 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | inband_8_80 | inband_EMG_ECG | FBCCA | 59.75 | -1.14 | 54.70 | -2.31 |
| ssvep_beta | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | inband_8_80 | inband_EMG_ECG | SSVEPformer | 71.64 | -0.25 | 69.41 | +12.27 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | broadband | all4 | CNNFormer | 31.04 | -0.79 | 28.73 | +2.37 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | broadband | all4 | FBCCA | 59.75 | -1.68 | 55.99 | -1.66 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | broadband | all4 | SSVEPformer | 71.64 | -0.18 | 70.60 | +6.07 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | broadband | inband_EMG_ECG | CNNFormer | 31.04 | -0.79 | 28.12 | +5.04 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | broadband | inband_EMG_ECG | FBCCA | 59.75 | -1.68 | 55.08 | -2.07 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | broadband | inband_EMG_ECG | SSVEPformer | 71.64 | -0.18 | 70.35 | +10.86 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | composite | all | CNNFormer | 31.04 | -0.79 | 27.95 | +1.43 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | composite | all | FBCCA | 59.75 | -1.68 | 54.60 | -1.94 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | composite | all | SSVEPformer | 71.64 | -0.18 | 70.48 | +9.52 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | inband_8_80 | all4 | CNNFormer | 31.04 | -0.79 | 27.07 | +8.30 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | inband_8_80 | all4 | FBCCA | 59.75 | -1.68 | 54.39 | -2.08 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | inband_8_80 | all4 | SSVEPformer | 71.64 | -0.18 | 69.02 | +14.82 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | inband_8_80 | inband_EMG_ECG | CNNFormer | 31.04 | -0.79 | 27.78 | +7.00 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | inband_8_80 | inband_EMG_ECG | FBCCA | 59.75 | -1.68 | 54.69 | -2.32 |
| ssvep_beta | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | inband_8_80 | inband_EMG_ECG | SSVEPformer | 71.64 | -0.18 | 70.08 | +12.94 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | broadband | all4 | CNNFormer | 67.14 | -10.14 | 53.21 | -4.50 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | broadband | all4 | FBCCA | 62.50 | -4.79 | 54.05 | -5.87 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | broadband | all4 | SSVEPformer | 81.07 | -3.50 | 73.91 | -2.33 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | broadband | inband_EMG_ECG | CNNFormer | 67.14 | -10.14 | 51.38 | +0.41 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | broadband | inband_EMG_ECG | FBCCA | 62.50 | -4.79 | 51.86 | -7.04 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | broadband | inband_EMG_ECG | SSVEPformer | 81.07 | -3.50 | 71.88 | -1.24 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | composite | all | CNNFormer | 67.14 | -10.14 | 54.33 | -0.98 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | composite | all | FBCCA | 62.50 | -4.79 | 52.55 | -6.31 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | composite | all | SSVEPformer | 81.07 | -3.50 | 75.88 | -0.17 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | inband_8_80 | all4 | CNNFormer | 67.14 | -10.14 | 45.37 | +2.17 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | inband_8_80 | all4 | FBCCA | 62.50 | -4.79 | 50.80 | -7.18 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | inband_8_80 | all4 | SSVEPformer | 81.07 | -3.50 | 68.43 | +2.67 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | inband_8_80 | inband_EMG_ECG | CNNFormer | 67.14 | -10.14 | 50.93 | +1.62 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | inband_8_80 | inband_EMG_ECG | FBCCA | 62.50 | -4.79 | 51.66 | -7.04 |
| ssvep_bench | cross_dataset_zero_shot | V1_SingleCh_PB_MSE | inband_8_80 | inband_EMG_ECG | SSVEPformer | 81.07 | -3.50 | 71.65 | -0.44 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | broadband | all4 | CNNFormer | 67.14 | -0.57 | 64.42 | +6.70 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | broadband | all4 | FBCCA | 62.50 | -1.00 | 59.27 | -0.64 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | broadband | all4 | SSVEPformer | 81.07 | -0.07 | 79.95 | +3.70 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | broadband | inband_EMG_ECG | CNNFormer | 67.14 | -0.57 | 63.60 | +12.63 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | broadband | inband_EMG_ECG | FBCCA | 62.50 | -1.00 | 58.42 | -0.47 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | broadband | inband_EMG_ECG | SSVEPformer | 81.07 | -0.07 | 79.45 | +6.32 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | composite | all | CNNFormer | 67.14 | -0.57 | 63.12 | +7.81 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | composite | all | FBCCA | 62.50 | -1.00 | 57.67 | -1.19 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | composite | all | SSVEPformer | 81.07 | -0.07 | 79.88 | +3.83 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | inband_8_80 | all4 | CNNFormer | 67.14 | -0.57 | 61.23 | +18.03 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | inband_8_80 | all4 | FBCCA | 62.50 | -1.00 | 56.95 | -1.02 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | inband_8_80 | all4 | SSVEPformer | 81.07 | -0.07 | 78.55 | +12.79 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | inband_8_80 | inband_EMG_ECG | CNNFormer | 67.14 | -0.57 | 63.31 | +14.01 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | inband_8_80 | inband_EMG_ECG | FBCCA | 62.50 | -1.00 | 58.39 | -0.30 |
| ssvep_bench | cross_dataset_zero_shot | V2_DenoFlow_MC_Flow | inband_8_80 | inband_EMG_ECG | SSVEPformer | 81.07 | -0.07 | 79.33 | +7.24 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | broadband | all4 | CNNFormer | 67.14 | -0.50 | 64.37 | +6.65 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | broadband | all4 | FBCCA | 62.50 | -0.36 | 58.97 | -0.94 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | broadband | all4 | SSVEPformer | 81.07 | -0.14 | 80.06 | +3.81 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | broadband | inband_EMG_ECG | CNNFormer | 67.14 | -0.50 | 63.55 | +12.59 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | broadband | inband_EMG_ECG | FBCCA | 62.50 | -0.36 | 57.94 | -0.95 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | broadband | inband_EMG_ECG | SSVEPformer | 81.07 | -0.14 | 79.70 | +6.57 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | composite | all | CNNFormer | 67.14 | -0.50 | 63.43 | +8.12 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | composite | all | FBCCA | 62.50 | -0.36 | 56.83 | -2.02 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | composite | all | SSVEPformer | 81.07 | -0.14 | 80.02 | +3.98 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | inband_8_80 | all4 | CNNFormer | 67.14 | -0.50 | 61.05 | +17.84 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | inband_8_80 | all4 | FBCCA | 62.50 | -0.36 | 56.58 | -1.40 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | inband_8_80 | all4 | SSVEPformer | 81.07 | -0.14 | 78.92 | +13.16 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | inband_8_80 | inband_EMG_ECG | CNNFormer | 67.14 | -0.50 | 63.27 | +13.96 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | inband_8_80 | inband_EMG_ECG | FBCCA | 62.50 | -0.36 | 57.79 | -0.90 |
| ssvep_bench | cross_dataset_zero_shot | V3_DenoFlow_MC_ComplexSpec | inband_8_80 | inband_EMG_ECG | SSVEPformer | 81.07 | -0.14 | 79.55 | +7.46 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | broadband | all4 | CNNFormer | 67.14 | -0.14 | 64.91 | +7.19 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | broadband | all4 | FBCCA | 62.50 | -1.50 | 58.82 | -1.09 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | broadband | all4 | SSVEPformer | 81.07 | -0.00 | 80.67 | +4.43 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | broadband | inband_EMG_ECG | CNNFormer | 67.14 | -0.14 | 64.01 | +13.04 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | broadband | inband_EMG_ECG | FBCCA | 62.50 | -1.50 | 57.91 | -0.98 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | broadband | inband_EMG_ECG | SSVEPformer | 81.07 | -0.00 | 80.31 | +7.19 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | composite | all | CNNFormer | 67.14 | -0.14 | 64.05 | +8.74 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | composite | all | FBCCA | 62.50 | -1.50 | 56.86 | -2.00 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | composite | all | SSVEPformer | 81.07 | -0.00 | 80.38 | +4.33 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | inband_8_80 | all4 | CNNFormer | 67.14 | -0.14 | 61.75 | +18.55 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | inband_8_80 | all4 | FBCCA | 62.50 | -1.50 | 56.98 | -1.00 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | inband_8_80 | all4 | SSVEPformer | 81.07 | -0.00 | 79.43 | +13.66 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | inband_8_80 | inband_EMG_ECG | CNNFormer | 67.14 | -0.14 | 63.80 | +14.50 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | inband_8_80 | inband_EMG_ECG | FBCCA | 62.50 | -1.50 | 57.73 | -0.96 |
| ssvep_bench | cross_dataset_zero_shot | V4_DenoFlow_MC_CLS | inband_8_80 | inband_EMG_ECG | SSVEPformer | 81.07 | -0.00 | 80.24 | +8.15 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | broadband | all4 | CNNFormer | 67.14 | -0.50 | 62.87 | +5.15 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | broadband | all4 | FBCCA | 62.50 | +0.29 | 58.88 | -1.04 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | broadband | all4 | SSVEPformer | 81.07 | -0.36 | 79.46 | +3.22 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | broadband | inband_EMG_ECG | CNNFormer | 67.14 | -0.50 | 61.57 | +10.61 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | broadband | inband_EMG_ECG | FBCCA | 62.50 | +0.29 | 57.63 | -1.27 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | broadband | inband_EMG_ECG | SSVEPformer | 81.07 | -0.36 | 78.80 | +5.67 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | composite | all | CNNFormer | 67.14 | -0.50 | 63.55 | +8.24 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | composite | all | FBCCA | 62.50 | +0.29 | 58.14 | -0.71 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | composite | all | SSVEPformer | 81.07 | -0.36 | 79.59 | +3.55 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | inband_8_80 | all4 | CNNFormer | 67.14 | -0.50 | 57.91 | +14.71 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | inband_8_80 | all4 | FBCCA | 62.50 | +0.29 | 55.10 | -2.88 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | inband_8_80 | all4 | SSVEPformer | 81.07 | -0.36 | 77.10 | +11.34 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | inband_8_80 | inband_EMG_ECG | CNNFormer | 67.14 | -0.50 | 60.91 | +11.61 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | inband_8_80 | inband_EMG_ECG | FBCCA | 62.50 | +0.29 | 57.28 | -1.42 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_ComplexSpec | inband_8_80 | inband_EMG_ECG | SSVEPformer | 81.07 | -0.36 | 78.51 | +6.42 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | broadband | all4 | CNNFormer | 67.14 | -0.93 | 63.76 | +6.04 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | broadband | all4 | FBCCA | 62.50 | +0.00 | 59.15 | -0.76 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | broadband | all4 | SSVEPformer | 81.07 | -0.21 | 79.86 | +3.61 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | broadband | inband_EMG_ECG | CNNFormer | 67.14 | -0.93 | 62.60 | +11.63 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | broadband | inband_EMG_ECG | FBCCA | 62.50 | +0.00 | 58.00 | -0.89 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | broadband | inband_EMG_ECG | SSVEPformer | 81.07 | -0.21 | 78.92 | +5.79 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | composite | all | CNNFormer | 67.14 | -0.93 | 63.98 | +8.67 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | composite | all | FBCCA | 62.50 | +0.00 | 58.07 | -0.79 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | composite | all | SSVEPformer | 81.07 | -0.21 | 79.81 | +3.76 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | inband_8_80 | all4 | CNNFormer | 67.14 | -0.93 | 59.26 | +16.06 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | inband_8_80 | all4 | FBCCA | 62.50 | +0.00 | 55.36 | -2.62 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | inband_8_80 | all4 | SSVEPformer | 81.07 | -0.21 | 77.60 | +11.84 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | inband_8_80 | inband_EMG_ECG | CNNFormer | 67.14 | -0.93 | 61.95 | +12.64 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | inband_8_80 | inband_EMG_ECG | FBCCA | 62.50 | +0.00 | 57.60 | -1.10 |
| ssvep_bench | within_subject_bridge | WithinSubj_DenoFlow_FLOW_CLS | inband_8_80 | inband_EMG_ECG | SSVEPformer | 81.07 | -0.21 | 78.67 | +6.58 |

## 2. Cross-Task Blind DenoFlow Generalization (MI 22-ch LOSO & Sleep Cross-Dataset, No Manual Alpha)

| Task | Dataset | Paradigm | Condition | Decoder | Clean (%) | ΔClean (pp) | Denoised (%) | Gain vs Noisy (pp) |
|---|---|---|---|---|---:|---:|---:|---:|
| mi | mi_bci | cross_session | composite_EOG+EMG | frozen_clean/none/EEGNetRef | 49.27 | -0.85 | 44.77 | +13.88 |
| mi | mi_bci | cross_session | composite_EOG+EMG | frozen_clean/none/IFNet | 76.70 | -1.58 | 69.26 | +12.23 |
| mi | mi_bci | cross_session | composite_EOG+EMG | noise_augmented/none/EEGNetRef | 41.74 | -0.39 | 41.19 | +5.99 |
| mi | mi_bci | cross_session | composite_EOG+EMG | noise_augmented/none/IFNet | 70.56 | -0.35 | 66.97 | +10.28 |
| mi | mi_bci | cross_session | standard_4art | frozen_clean/none/EEGNetRef | 49.27 | -0.85 | 45.30 | +10.81 |
| mi | mi_bci | cross_session | standard_4art | frozen_clean/none/IFNet | 76.70 | -1.58 | 70.34 | +7.34 |
| mi | mi_bci | cross_session | standard_4art | noise_augmented/none/EEGNetRef | 41.74 | -0.39 | 40.35 | +4.29 |
| mi | mi_bci | cross_session | standard_4art | noise_augmented/none/IFNet | 70.56 | -0.35 | 67.52 | +8.06 |
| sleep | sleepedf78 | cross_dataset(mass2sleepedf) | composite_EOG+EMG | frozen_clean/none/AttnSleep | 66.44 | -9.45 | 42.45 | -14.64 |
| sleep | sleepedf78 | cross_dataset(mass2sleepedf) | composite_EOG+EMG | frozen_clean/none/DeepSleepNet | 77.51 | -14.93 | 52.03 | -3.71 |
| sleep | sleepedf78 | cross_dataset(mass2sleepedf) | composite_EOG+EMG | noise_augmented/none/AttnSleep | 68.08 | -12.21 | 45.84 | -14.59 |
| sleep | sleepedf78 | cross_dataset(mass2sleepedf) | composite_EOG+EMG | noise_augmented/none/DeepSleepNet | 77.49 | -14.88 | 54.84 | -12.29 |
| sleep | sleepedf78 | cross_dataset(mass2sleepedf) | standard_4art | frozen_clean/none/AttnSleep | 66.44 | -9.45 | 48.96 | -1.01 |
| sleep | sleepedf78 | cross_dataset(mass2sleepedf) | standard_4art | frozen_clean/none/DeepSleepNet | 77.51 | -14.93 | 54.27 | -2.34 |
| sleep | sleepedf78 | cross_dataset(mass2sleepedf) | standard_4art | noise_augmented/none/AttnSleep | 68.08 | -12.21 | 49.59 | -12.05 |
| sleep | sleepedf78 | cross_dataset(mass2sleepedf) | standard_4art | noise_augmented/none/DeepSleepNet | 77.49 | -14.88 | 55.25 | -15.57 |
| sleep | mass_ss3 | cross_dataset(sleepedf2mass) | composite_EOG+EMG | frozen_clean/none/AttnSleep | 68.95 | -3.19 | 51.48 | -2.20 |
| sleep | mass_ss3 | cross_dataset(sleepedf2mass) | composite_EOG+EMG | frozen_clean/none/DeepSleepNet | 77.47 | -4.50 | 60.74 | +11.77 |
| sleep | mass_ss3 | cross_dataset(sleepedf2mass) | composite_EOG+EMG | noise_augmented/none/AttnSleep | 69.15 | -2.01 | 55.46 | -6.66 |
| sleep | mass_ss3 | cross_dataset(sleepedf2mass) | composite_EOG+EMG | noise_augmented/none/DeepSleepNet | 77.18 | -2.79 | 60.74 | -3.58 |
| sleep | mass_ss3 | cross_dataset(sleepedf2mass) | standard_4art | frozen_clean/none/AttnSleep | 68.95 | -3.19 | 59.80 | +12.21 |
| sleep | mass_ss3 | cross_dataset(sleepedf2mass) | standard_4art | frozen_clean/none/DeepSleepNet | 77.47 | -4.50 | 65.85 | +17.82 |
| sleep | mass_ss3 | cross_dataset(sleepedf2mass) | standard_4art | noise_augmented/none/AttnSleep | 69.15 | -2.01 | 61.05 | -3.46 |
| sleep | mass_ss3 | cross_dataset(sleepedf2mass) | standard_4art | noise_augmented/none/DeepSleepNet | 77.18 | -2.79 | 67.09 | -1.73 |
