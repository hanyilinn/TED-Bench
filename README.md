# MTB-EEG: Multi-Task Downstream Evaluation Benchmark for EEG Denoising Models

**MTB-EEG** is a unified, leakage-safe benchmark for evaluating EEG denoising models not only on waveform reconstruction, but on **real downstream BCI and clinical decoding performance** across four distinct physiological regimes:

| Task | Datasets | Paradigms | Decoders | Primary Metric | Spectral Regime |
|---|---|---|---|---|---|
| **Motor Imagery (MI)** | BCIC-IV-2a, OpenBMI MI | Cross-session, Zero-cal | EEGNet, IFNet | Balanced Accuracy | Mu / Beta ERD/ERS (8–30 Hz) |
| **Sleep Staging** | Sleep-EDF-78, MASS-SS3 | Subject-wise, Cross-night | AttnSleep, DeepSleepNet | Macro-F1 (5-stage) | Slow-wave Delta / N3 (0.5–4 Hz) |
| **Emotion Recognition** | DEAP | 5-fold Trial CV (V / A) | TSception, DeepConvNet | Macro-F1 (Valence/Arousal) | Broadband Spatiotemporal (4–45 Hz) |
| **SSVEP** | Tsinghua Benchmark-40, BETA-40 | Cross-block, LOSO (1.0 s) | FBCCA, CNN-Former, SSVEPformer | Balanced Accuracy (40-class) | Narrowband Steady-State Harmonics |

## Why MTB-EEG?

Conventional EEG denoising papers evaluate models solely by signal reconstruction metrics (`RRMSE`, `CC`, `ΔSNR`) on synthetic mixtures. **MTB-EEG** evaluates the full four-layer picture:

1. **Layer 1 — Same-Domain Signal Quality**: `RRMSE`, `CC`, measured `SNR_in`/`SNR_out`, `ΔSNR`, and per-band log-PSD distortion (`delta`, `theta`, `alpha`, `beta`, `low_gamma`) strictly aligned to each decoder's input sampling domain.
2. **Layer 2 — Downstream Task Performance**: Subject/fold-level decoding scores across **three deployment protocols**:
   - **P1 (`frozen_clean`)**: Clean-trained fixed decoder (plug-and-play test-time denoising).
   - **P2 (`noise_augmented`)**: Noise-augmented fixed decoder (testing whether denoising adds value over robust training).
   - **P3 (`denoiser_aware`)**: Decoder co-trained with the denoiser in the loop.
3. **Layer 3 — Utility & Safety Estimands**: `corruption_loss`, `plugin_gain`, `system_gain_vs_frozen`, **`clean_preservation_gain`** (damage inflicted on clean EEG), `remaining_gap`, `recovery_fraction`, and `negative_gain_unit_fraction`, paired with 5,000× cluster bootstrap 95% CIs and Holm-Bonferroni corrected Wilcoxon tests.
4. **Layer 4 — Deployment Efficiency**: Parameter count, latency (ms/trial), real-time factor, peak GPU memory, and causality.

## Quickstart (Zero Data Download, Runs on CPU in Seconds)

```bash
pip install -e .
mtb-eeg quickstart --output runs/quickstart
```

## Evaluate Your Own EEG Denoising Model

Subclass `BaseDenoiser` and call `evaluate()` — zero decoder retraining required in **Quick Track (P1 + P2)**:

```python
from mtb_eeg import BaseDenoiser, IdentityDenoiser, WaveletBayesDenoiser, evaluate

class MyDenoiser(BaseDenoiser):
    name = "MyModel"
    mode = "blind"            # or "oracle_artifact"
    spatial = "single_channel"  # or "multi_channel"

    def denoise(self, x, sfreq, artifact_type=None, channel_names=None, task=None):
        # x: np.ndarray [N, C, T] -> return denoised array of identical shape
        return my_forward(x, sfreq)
```

See [`examples/evaluate_custom_denoiser.py`](examples/evaluate_custom_denoiser.py) for a runnable end-to-end example.

## License

Apache License 2.0.
