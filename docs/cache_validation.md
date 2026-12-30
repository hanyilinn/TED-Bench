# TED-Bench v3 cache validation

The following observations come from one historical record per format. Ranges are descriptive. Rejecting a different participant based on those extrema would discard valid trials.

| Source | Main arrays | Observed range | Rate and units |
|---|---|---|---|
| BCIC-IV-2a A01 training MAT | EEG_data float32 [22, 1000, 288], label float64 [288, 1] with classes 1–4 | −76.51367 to 99.95117 | The loader specifies 250 Hz. Conversion uses µV. |
| Sleep-EDF SC4001E0 NPZ | x float32 [841, 2, 3000], y int32 [841] with classes 0–4 | −0.000166103 to 0.000158863 | 100 Hz, volts |
| MASS SS3 01-03-0001-PSG NPZ | x float32 [1008, 3000], y int32 [1008] with classes 0–4 | −498.419 to 410.355 | 100 Hz, µV |

The BCIC loader expects Fz, FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2, CP4, P1, Pz, P2, POz. MAT arrays alone cannot establish electrode identities. The official [2a description](https://bbci.de/competition/iv/desc_2a.pdf) defines the cue codes. Training uses 769 through 772 and evaluation uses 783 plus the separate class labels.

For sleep, the conversion writes numeric x, y and fs plus ch_label. Sleep-EDF channels are EEG Fpz-Cz and EEG Pz-Oz, in that order. The decoder reads the first. MASS uses EEG C3-LER. The historical Sleep-EDF archive also had header_raw and header_annotation. The MASS archive had start_datetime, file_duration, epoch_duration, n_all_epochs and n_epochs. Those archival fields are unnecessary for decoding. The loader reads signal and label arrays without unpickling header objects.

## Before reporting an official score

1. Convert the same licensed source recordings in a separate data environment. Check event counts, ordered labels, channel mapping, physical units and epoch boundaries against the archived cache. Compare samples and report maximum absolute error. Inspect the original extraction code if the two outputs differ.
2. Compare the 256 Hz MI inputs, 100 Hz sleep inputs and trial-level DEAP scores with frozen P1 and P2 decoders on fixed splits. Confirm the DEAP threshold at exactly 5 and check segment normalization against stored predictions.
3. Check all four bank digests and the full permutation hashes in [artifact_reference.json](../src/mtb_eeg/data_prep/artifact_reference.json). The test sets contain 340 EOG, 560 EMG, 360 ECG and 276 motion rows. Require a verified match before reporting a paper-comparable score.
4. Confirm each decoder manifest points to the corresponding local cache and matches the released weight hashes. A successful synthetic run establishes software compatibility only.

Keep EEG, derived samples, per-trial predictions and participant metadata in the authorized data environment. Record aggregate error and pass/fail outcomes separately.
