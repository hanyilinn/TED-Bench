# Data access and preparation

Obtain the recordings yourself. Honor study-specific agreements, consent, data security and institutional approvals. Apply for DEAP and MASS access individually. Keep recordings and derived signal arrays outside Git and all weight repositories.

Install `pip install -e ".[prepare]"`. The default home is `~/.ted-bench`. Set `TED_BENCH_HOME` or override individual directories using `TED_BENCH_DATA_DIR`, `TED_BENCH_CACHE_DIR`, `TED_BENCH_WEIGHTS_DIR` and `TED_BENCH_OUTPUT_DIR`. Defaults are data, cache, weights and output respectively. Use a fresh cache when changing raw records. Paths below are relative to the data directory.

## Cohorts

| Prepare argument | Source and required citation | Layout |
|---|---|---|
| bcic_iv_2a | [BCI Competition IV](https://bbci.de/competition/iv/) and [Graz 2a protocol](https://bbci.de/competition/iv/desc_2a.pdf), Brunner et al. | `bcic_iv_2a/A01T.gdf`, A01E.gdf and A01E.mat (classlabel), through A09. Alternatively A01/training.mat and A01/evaluation.mat through A09. |
| openbmi | [GigaDB 100542](https://doi.org/10.5524/100542), Lee et al. | `openbmi/raw/session1/s1/sess01_subj01_EEG_MI.mat` and corresponding files for both sessions, 54 participants. The converter derives the 20-channel montage. |
| deap | [DEAP paper](https://doi.org/10.1109/T-AFFC.2011.15), Koelstra et al. See [DEAP access](#deap-access). Only open trusted pickles. | `deap/data_preprocessed_python/s01.dat` through s32.dat. Remove 3 s baseline, retain 28 channels. Valence and arousal use >5. The zero-based development IDs are 0, 1, 5, 9, 13, 14, 16, 17, 21, 25, 29 and 30. The other 20 participants form the evaluation set. |
| sleep | [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/), Kemp et al., and [MASS SS3](https://ceams-carsm.ca/en/MASS/), O'Reilly et al. Follow MASS access requirements. | Under `sleep/` place SC PSG and Hypnogram EDF pairs and 01-03-xxxx-PSG.edf with matching Base annotations. Expect 153 SC and 62 MASS recordings. |
| ssvep_benchmark | [Tsinghua Benchmark database](https://bci.med.tsinghua.edu.cn/download.html), Wang et al. | `ssvep/BenchData/S1.mat` through S35.mat and Freq_Phase.mat. |
| ssvep_beta | [Tsinghua BETA database](https://bci.med.tsinghua.edu.cn/download.html), Liu et al. | `ssvep/BETA/S1.mat` through S70.mat. The final block is held out and the penultimate block is used for validation in both SSVEP cohorts. |

```sh
ted-bench prepare bcic_iv_2a
ted-bench prepare openbmi
ted-bench prepare deap
ted-bench prepare sleep
ted-bench prepare ssvep_benchmark
ted-bench prepare ssvep_beta
ted-bench prepare artifacts
```

Use `ted-bench prepare all` when all sources are available. Existing Sleep NPZs can be placed in `sleep/sleepEDF_78/eeg_fpz_pzoz/` and `sleep/MASS-SS3/eeg_fpz_cz/`. Generated NPZs go into the cache under sleep_npz. See [cache validation](cache_validation.md) for units and remaining historical parity checks.

## DEAP access

The former dataset site redirects to a school homepage. We could not verify a replacement application form. The [paper](https://doi.org/10.1109/T-AFFC.2011.15) identifies the dataset and its authors.

1. Use the contact details on [co-author Ioannis Patras’s QMUL profile](https://www.qmul.ac.uk/eecs/people/profiles/patrasioannis.html) to ask where to submit a DEAP access request. Include your institutional affiliation and research purpose. Ask for the current agreement and the official download route for the preprocessed Python release.
2. Follow the provider’s instructions for authorization. After approval, extract the 32 participant files under `deap/data_preprocessed_python/` in your data directory.
3. Run `ted-bench prepare deap`. Keep the recordings and derived caches within the approved environment.

## Artifact banks

Under `artifacts/` supply lawful local copies of EOG_all_epochs.npy, EMG_all_epochs.npy, ECG_all_epochs.npy and motion_all_epochs.npy. Each window contains 512 samples at 256 Hz.

| Source | Rows | Attribution and source preparation |
|---|---:|---|
| EOG | 3400 | [EEGdenoiseNet](https://github.com/ncclabsustech/EEGdenoiseNet), Zhang et al. Use the 256 Hz bank. |
| EMG | 5598 | Same dataset. The injector applies a 5 Hz high-pass. |
| ECG | 3600 | [MIT-BIH Arrhythmia 1.0.0](https://physionet.org/content/mitdb/1.0.0/), Moody and Mark. Extract .hea/.dat pairs under artifacts/mitdb. The candidate reconstruction uses channel 0, a 45 Hz low-pass, 360→256 Hz, non-overlapping 2 s windows and seeded sampling. Only the recognized CT-DCENet array digest triggers the archived 3600-row permutation. |
| motion | 2760 | [PhysioNet Motion Artifact Contaminated fNIRS and EEG Data 1.0.0](https://physionet.org/content/motion-artifact/1.0.0/), Sweeney et al., IEEE TITB 2012. Extract EEG-csv.zip under artifacts/motion. The study description lists 24 recordings from six subjects. The provider lists 23 CSV trials. Column 3 minus column 2, 2048→256 Hz and non-overlapping 2 s windows are reconstruction choices. The 0.1–100 Hz fourth-order forward-backward Butterworth filter follows Dora and Holcman, IEEE TNSRE 2022. |

Cite each dataset, its associated paper and PhysioNet where required. Only providers can authorize distribution.

The split generator resets RandomState(1) per bank, advances it by a 4514-row clean permutation, then permutes the artifact rows for 80/10/10 splits. It checks the complete permutation digest, test indices and NPY SHA-256. The verified cache is under denoisers/noise_source. Missing historical ECG record selection and motion polarity/window order can prevent a raw reconstruction from matching. `ted-bench prepare artifacts --allow-unverified` writes to experimental_artifacts for investigation only. The official evaluator requires the four verified banks. Use synthetic mode if you do not have access.
