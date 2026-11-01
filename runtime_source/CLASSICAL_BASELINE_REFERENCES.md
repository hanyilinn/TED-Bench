# Classical baseline provenance for protocol v4.1

The benchmark calls upstream packages directly. It does not copy or rewrite the
Wavelet thresholding or Artifact Subspace Reconstruction algorithms.

## WaveletBayes

- API: `skimage.restoration.denoise_wavelet`
- Upstream: https://github.com/scikit-image/scikit-image
- Transform backend: https://github.com/PyWavelets/pywt
- Pinned versions: scikit-image 0.25.2, PyWavelets 1.8.0
- Parameters: package-documented BayesShrink soft thresholding with the default
  `db1` wavelet, automatic noise estimation, and `rescale_sigma=True`.
- EEG adaptation: call the upstream 1-D implementation independently for every
  trial and channel. No labels, clean targets, or artifact types are supplied.

The scikit-image reference describes BayesShrink as a separate adaptive soft
threshold for each wavelet subband. PyWavelets supplies the discrete transform,
inverse transform, and thresholding primitives.

## ASR

- API: `meegkit.asr.ASR`
- Upstream: https://github.com/nbara/python-meegkit
- Original EEGLAB lineage: https://github.com/sccn/clean_rawdata
- Pinned versions: meegkit 0.2.0, pyriemann 0.7
- Parameters: MEEGkit 0.2.0 documented defaults (`cutoff=5`, Euclidean
  covariance path, 0.5 s windows, 0.66 overlap, SCM estimator).
- Calibration: exactly 60 s of clean EEG selected round-robin across the
  current fold's fit subjects. Validation and test subjects are excluded.
- State isolation: calibration is copied into a fresh ASR instance for fit,
  validation, and every test condition so online state cannot cross partitions.

MEEGkit was selected over ASRpy because the current MEEGkit release directly
supports three-dimensional EEG epochs and includes recent fixes for ASR
calibration, reconstruction, overlap, covariance weighting, and determinism.

## Benchmark contract

Both methods consume the same immutable v4 clean/noisy arrays and variant mask
as the neural denoisers. Their outputs are content-hashed and then used by the
same frozen-clean, noise-augmented, and denoiser-aware decoder protocols.
