# Decoder-domain SNR at nominal 0 dB

Power is pooled over samples within each subject or fold. Subjects or folds have equal weight in the reported dB mean and sample SD. Offset equals the mean minus 0 dB. Independent z-scoring drives both component powers toward one. The pre-z-score rows quantify physical SNR at the same input rate and window.

| Dataset | Artifact | Decoder domain | Mean ± SD (dB) |
|---|---|---|---:|
| mi_bci | EOG | EEGNetRef, 256 Hz, manifest ERD crop with no post-injection bandpass | 0.046 ± 0.093 |
| mi_bci | EOG | IFNet, 256 Hz, ERD crop then causal 4–16 and 16–40 Hz filter bank | 12.000 ± 0.555 |
| mi_bci | EMG | EEGNetRef, 256 Hz, manifest ERD crop with no post-injection bandpass | 0.199 ± 0.099 |
| mi_bci | EMG | IFNet, 256 Hz, ERD crop then causal 4–16 and 16–40 Hz filter bank | 5.785 ± 0.634 |
| mi_bci | ECG | EEGNetRef, 256 Hz, manifest ERD crop with no post-injection bandpass | 0.007 ± 0.136 |
| mi_bci | ECG | IFNet, 256 Hz, ERD crop then causal 4–16 and 16–40 Hz filter bank | -0.151 ± 0.615 |
| mi_bci | motion | EEGNetRef, 256 Hz, manifest ERD crop with no post-injection bandpass | 0.024 ± 0.082 |
| mi_bci | motion | IFNet, 256 Hz, ERD crop then causal 4–16 and 16–40 Hz filter bank | 9.313 ± 0.559 |
| mi_bci | EOG+EMG | EEGNetRef, 256 Hz, manifest ERD crop with no post-injection bandpass | -0.087 ± 0.093 |
| mi_bci | EOG+EMG | IFNet, 256 Hz, ERD crop then causal 4–16 and 16–40 Hz filter bank | 7.655 ± 0.650 |
| openbmi_mi | EOG | EEGNetRef, 256 Hz, manifest ERD crop with no post-injection bandpass | -0.227 ± 0.710 |
| openbmi_mi | EOG | IFNet, 256 Hz, ERD crop then causal 4–16 and 16–40 Hz filter bank | 9.647 ± 1.416 |
| openbmi_mi | EMG | EEGNetRef, 256 Hz, manifest ERD crop with no post-injection bandpass | -0.110 ± 0.776 |
| openbmi_mi | EMG | IFNet, 256 Hz, ERD crop then causal 4–16 and 16–40 Hz filter bank | 3.444 ± 1.412 |
| openbmi_mi | ECG | EEGNetRef, 256 Hz, manifest ERD crop with no post-injection bandpass | -0.277 ± 0.717 |
| openbmi_mi | ECG | IFNet, 256 Hz, ERD crop then causal 4–16 and 16–40 Hz filter bank | -2.492 ± 1.360 |
| openbmi_mi | motion | EEGNetRef, 256 Hz, manifest ERD crop with no post-injection bandpass | -0.249 ± 0.710 |
| openbmi_mi | motion | IFNet, 256 Hz, ERD crop then causal 4–16 and 16–40 Hz filter bank | 7.015 ± 1.422 |
| openbmi_mi | EOG+EMG | EEGNetRef, 256 Hz, manifest ERD crop with no post-injection bandpass | -0.544 ± 0.685 |
| openbmi_mi | EOG+EMG | IFNet, 256 Hz, ERD crop then causal 4–16 and 16–40 Hz filter bank | 5.145 ± 1.475 |
| emotion_deap | EOG | TSception and DeepConvNet, 128 Hz, 4 s segments before window z-score, no post-injection bandpass | -0.000 ± 0.000 |
| emotion_deap | EOG | TSception and DeepConvNet, 128 Hz, 28 × 512 window at network input after logits_for_trials preprocessing | -0.000 ± 0.000 |
| emotion_deap | EMG | TSception and DeepConvNet, 128 Hz, 4 s segments before window z-score, no post-injection bandpass | -0.000 ± 0.000 |
| emotion_deap | EMG | TSception and DeepConvNet, 128 Hz, 28 × 512 window at network input after logits_for_trials preprocessing | -0.000 ± 0.000 |
| emotion_deap | ECG | TSception and DeepConvNet, 128 Hz, 4 s segments before window z-score, no post-injection bandpass | 0.000 ± 0.000 |
| emotion_deap | ECG | TSception and DeepConvNet, 128 Hz, 28 × 512 window at network input after logits_for_trials preprocessing | 0.000 ± 0.000 |
| emotion_deap | motion | TSception and DeepConvNet, 128 Hz, 4 s segments before window z-score, no post-injection bandpass | -0.000 ± 0.000 |
| emotion_deap | motion | TSception and DeepConvNet, 128 Hz, 28 × 512 window at network input after logits_for_trials preprocessing | 0.000 ± 0.000 |
| emotion_deap | EOG+EMG | TSception and DeepConvNet, 128 Hz, 4 s segments before window z-score, no post-injection bandpass | 0.000 ± 0.000 |
| emotion_deap | EOG+EMG | TSception and DeepConvNet, 128 Hz, 28 × 512 window at network input after logits_for_trials preprocessing | 0.000 ± 0.000 |
| sleep | EOG | AttnSleep and DeepSleepNet, native 100 Hz after _to100, before epoch z-score | 3.793 ± 0.876 |
| sleep | EOG | AttnSleep, 100 Hz, independent epoch z-score | 0.000 ± 0.000 |
| sleep | EOG | DeepSleepNet, 100 Hz, independent epoch z-score | 0.000 ± 0.000 |
| sleep | EMG | AttnSleep and DeepSleepNet, native 100 Hz after _to100, before epoch z-score | 9.551 ± 0.850 |
| sleep | EMG | AttnSleep, 100 Hz, independent epoch z-score | 0.000 ± 0.000 |
| sleep | EMG | DeepSleepNet, 100 Hz, independent epoch z-score | 0.000 ± 0.000 |
| sleep | ECG | AttnSleep and DeepSleepNet, native 100 Hz after _to100, before epoch z-score | 3.806 ± 0.876 |
| sleep | ECG | AttnSleep, 100 Hz, independent epoch z-score | 0.000 ± 0.000 |
| sleep | ECG | DeepSleepNet, 100 Hz, independent epoch z-score | 0.000 ± 0.000 |
| sleep | motion | AttnSleep and DeepSleepNet, native 100 Hz after _to100, before epoch z-score | 3.963 ± 0.877 |
| sleep | motion | AttnSleep, 100 Hz, independent epoch z-score | 0.000 ± 0.000 |
| sleep | motion | DeepSleepNet, 100 Hz, independent epoch z-score | 0.000 ± 0.000 |
| sleep | EOG+EMG | AttnSleep and DeepSleepNet, native 100 Hz after _to100, before epoch z-score | 1.988 ± 0.010 |
| sleep | EOG+EMG | AttnSleep, 100 Hz, independent epoch z-score | 0.000 ± 0.000 |
| sleep | EOG+EMG | DeepSleepNet, 100 Hz, independent epoch z-score | 0.000 ± 0.000 |
| ssvep_bench | EOG | CNNFormer, 256 Hz, 6–50, 14–50 and 22–50 Hz full-trial filters then fixed 1 s crop | -3.072 ± 1.035 |
| ssvep_bench | EOG | SSVEPformer, 256 Hz, 8–64 Hz filter, fixed crop and complex FFT bins | -0.284 ± 0.861 |
| ssvep_bench | EOG | FBCCA, 256 Hz, fixed 1 s crop then five sub-bands ending at 96 Hz | 1.428 ± 1.374 |
| ssvep_bench | EMG | CNNFormer, 256 Hz, 6–50, 14–50 and 22–50 Hz full-trial filters then fixed 1 s crop | 1.039 ± 1.443 |
| ssvep_bench | EMG | SSVEPformer, 256 Hz, 8–64 Hz filter, fixed crop and complex FFT bins | 1.078 ± 1.300 |
| ssvep_bench | EMG | FBCCA, 256 Hz, fixed 1 s crop then five sub-bands ending at 96 Hz | -3.368 ± 1.763 |
| ssvep_bench | ECG | CNNFormer, 256 Hz, 6–50, 14–50 and 22–50 Hz full-trial filters then fixed 1 s crop | -1.399 ± 0.806 |
| ssvep_bench | ECG | SSVEPformer, 256 Hz, 8–64 Hz filter, fixed crop and complex FFT bins | -1.019 ± 0.701 |
| ssvep_bench | ECG | FBCCA, 256 Hz, fixed 1 s crop then five sub-bands ending at 96 Hz | 1.391 ± 1.602 |
| ssvep_bench | motion | CNNFormer, 256 Hz, 6–50, 14–50 and 22–50 Hz full-trial filters then fixed 1 s crop | -0.681 ± 0.831 |
| ssvep_bench | motion | SSVEPformer, 256 Hz, 8–64 Hz filter, fixed crop and complex FFT bins | -0.146 ± 0.743 |
| ssvep_bench | motion | FBCCA, 256 Hz, fixed 1 s crop then five sub-bands ending at 96 Hz | -1.588 ± 1.717 |
| ssvep_bench | EOG+EMG | CNNFormer, 256 Hz, 6–50, 14–50 and 22–50 Hz full-trial filters then fixed 1 s crop | -1.533 ± 0.984 |
| ssvep_bench | EOG+EMG | SSVEPformer, 256 Hz, 8–64 Hz filter, fixed crop and complex FFT bins | 0.293 ± 0.831 |
| ssvep_bench | EOG+EMG | FBCCA, 256 Hz, fixed 1 s crop then five sub-bands ending at 96 Hz | -1.634 ± 1.581 |
