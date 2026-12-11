<div align="center">

# TED-Bench

**A Unified Task-Oriented Benchmark for Evaluating EEG Denoising in Downstream Decoding**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2E8B57.svg)](LICENSE)
[![Scope](https://img.shields.io/badge/Scope-5%20Datasets%20%C2%B7%20123%20Units%20%C2%B7%2018%20Methods-26547C)](#benchmark-scope)
[![Matrix](https://img.shields.io/badge/Evaluated-3%2C931%20%2F%203%2C931%20Shards%20(100%25)-1E6F50)](#official-leaderboard)

[Overview](#why-ted-bench) · [Benchmark Scope](#benchmark-scope) · [Leaderboard](#official-leaderboard) · [Evaluate Your Denoiser](#evaluate-your-own-denoiser) · [Data & Reproducibility](#data-checkpoints--reproducibility) · [Citation](#citation)

</div>

---

Deep learning-based EEG denoisers are routinely ranked by synthetic single-channel waveform metrics (`RRMSE`, `CC`, `ΔSNR`), which do not verify whether discriminative neural structure survives for downstream decoding. **TED-Bench** is a leakage-safe, task-oriented EEG denoising benchmark that holds canonical downstream decoders frozen and standardizes front-end evaluation across **downstream utility**, **clean-signal safety**, and **computational efficiency**.

<p align="center">
  <img src="assets/fig1_motivation.png" alt="TED-Bench Overview: Waveform Proxy Mismatch vs. Multi-Task Downstream Evaluation" width="96%"/>
</p>

---

## Why TED-Bench?

A front-end EEG denoiser is operationally useful only when it restores downstream accuracy on corrupted recordings without distorting artifact-free EEG. TED-Bench enforces three first-principles design rules:

1. **Matched Counterfactual Evaluation (`TUG`, `CGR`, `Δ_clean`)**: Every method processes identical clean ($\mathbf{X}$), corrupted ($\widetilde{\mathbf{X}}$), and artifact-free pass-through ($f_\theta(\mathbf{X})$) trials under the same frozen decoders, jointly measuring **Task Utility Gain (`TUG`, $\Delta$pp)**, **Clean-Gap Recovery (`CGR`)**, **Clean-EEG Preservation ($\Delta_{\mathrm{clean}}$)**, simultaneous `EOG+EMG` stress, native-domain waveform fidelity (`CC`, `RRMSE`, `ΔSNR`), and duration-normalized compute cost (`ms/EEG-s`).
2. **Leakage-Safe Dual-Track Adaptation**: Artifact templates (`EOG`, `EMG`, `ECG` from EEGdenoiseNet; `motion` from PhysioNet) are split once into disjoint `80/10/10` train/val/test pools. Track 1 evaluates the 14 pretrained neural models zero-shot. Track 2 evaluates all 15 with cross-subject clean regularization with zero target-subject or target-dataset leakage and no test-time residual blending.
3. **Frozen Clean-Trained (`P1`) and Noise-Augmented (`P2`) Decoders**: Freezing all nine paradigm-specific decoders removes classifier-retraining confounds, enables single-pass benchmarking of new denoisers, and directly tests whether front-end denoising remains non-redundant over noise-augmented decoders (`P2`).

<details>
<summary><strong>View the Three-Stage TED-Bench Evaluation Pipeline Diagram</strong></summary>
<p align="center">
  <img src="assets/fig2_contract.png" alt="Three-Stage TED-Bench Pipeline" width="96%"/>
</p>
</details>

---

## Benchmark Scope

TED-Bench spans four physiologically orthogonal paradigms across five public datasets (**123 independent evaluation units**), **9 frozen canonical decoders**, **4 physiological artifact types** across a **10-point SNR grid (`-7` to `+2 dB`, 1 dB step)**, clean controls, and simultaneous `EOG+EMG` mixtures (`-5, -2, 0, +2 dB`). SSVEP mixtures are strictly calibrated by true in-band `[8–80 Hz]` power.

| Paradigm | Dataset (Split / Transfer) | Units ($N$) | Montage / Rate | Decoder / Front-End Band | Frozen Decoders (`P1` / `P2`) | Primary Metric & Neural Cue |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **Motor Imagery** | BCIC-IV-2a (cross-session) | 9 subj. | 22 ch / 256 Hz | 4–40 / 0.5–45 Hz | `EEGNet`, `IFNet` (P1 & P2) | Bal. Acc. (4-cls); $\mu/\beta$ ERD/ERS |
| **Motor Imagery** | OpenBMI (cross-session) | 54 subj. | 20 ch / 256 Hz | 4–40 / 0.5–45 Hz | `EEGNet`, `IFNet` (P1 & P2) | Bal. Acc. (2-cls); sensorimotor $\mu/\beta$ |
| **Emotion** | DEAP (5-fold CV) | 20 subj. | 28 ch / 128 Hz | 4–45 / 1–45 Hz | `TSception`, `DeepConvNet` (P1 & P2) | Macro-F1 (V/A); broadband 4–45 Hz |
| **Sleep Staging** | Sleep-EDF-78 → MASS-SS3 | 5 folds | 1 ch / 100 Hz | 0.5–35 / 0.3–40 Hz | `AttnSleep`, `DeepSleepNet` (P1 & P2) | Macro-F1 (5-stage); $\delta$ slow waves & spindles |
| **SSVEP BCI** | BETA-40 → Benchmark-40 | 35 subj. | 9 ch / 250 Hz | 8–80 / 6–90 Hz | P1: `CNN-Former`, `SSVEPformer` (+ `FBCCA`); P2: `CNN-Former` | Bal. Acc. (40-cls); phase-locked harmonics |

---

## Official Leaderboard

All **3,931/3,931 shards** are complete, with zero missing unit rows. The table ranks Track 2 and classical methods by mean P1 gain across four held-out artifacts and ten SNRs. **Bold** marks the best and *italic* the second-best result per metric (lower compute is better). A `†` marks a positive gain with Holm-adjusted *q* < 0.05. We pool the two-sided `wilcoxon_p` values from the paired CSV across Track 2 and classical methods within each dataset and protocol (18 tests, 17 on sleep). The CSV’s `holm_q` uses within-track families. ASR means cover its four applicable multi-channel datasets. Compute is averaged across datasets in milliseconds per scored EEG-second (1 s for SSVEP).

| Method | Family | MI-2a ($\Delta$pp) | OpenBMI ($\Delta$pp) | DEAP ($\Delta$pp) | Sleep ($\Delta$pp) | SSVEP-Deep ($\Delta$pp) | Mean $\Delta$pp (P1) | $\Delta_{\mathrm{clean}}$ (P1) | Mean $\Delta$pp (P2) | Track 1 ZS (P1) | Compute (ms/EEG-s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Clean / Noisy (%)* | *P1 Anchor* | *63.0 / 45.5* | *63.9 / 59.0* | *54.4 / 41.3* | *73.2 / 39.4* | *74.1 / 53.9* | *Drop −17.91* | *0.00* | *—* | *Drop −17.91* | *—* |
| DenoFlow | Flow | **+12.12** | **+3.11**† | +7.32† | +19.19 | **+15.71**† | **+11.49** | −1.45 | **+4.82** | — | 4.04 |
| Diff-ADN | Diff.-Ref. | +8.28 | +2.02† | +9.77† | +19.62 | +5.07† | *+8.95* | −1.28 | +3.02 | **+4.44** | 6.75 |
| DenoFlow-1D | Flow | *+8.46* | *+2.38*† | **+11.20**† | +21.08 | −2.46 | +8.13 | −3.34 | +1.45 | +2.03 | 14.02 |
| STAND-Net | SNN | +7.94 | +1.91† | +7.60† | +18.25 | +3.43† | +7.83 | −1.86 | +2.57 | −1.89 | 44.81 |
| GCTNet | CNN–Transf. | +7.00 | +1.28 | +10.60† | *+21.47* | −2.18 | +7.63 | −3.32 | +1.25 | −9.23 | 4.70 |
| BandRouteNet | Band-Routing | +7.96 | +1.78† | +9.65† | +21.38 | −3.46 | +7.46 | −3.32 | +0.56 | *+4.02* | 28.93 |
| EEGIFNet | Hybrid | +8.00 | +2.24† | +7.60† | +15.28 | +3.83† | +7.39 | −2.05 | +2.11 | −1.21 | 1.34 |
| MTGNet | Mamba–Transf. | +6.60 | +1.31† | *+11.19*† | **+21.82** | −5.22 | +7.14 | −2.92 | −0.69 | −2.41 | 95.62 |
| ResCNN | CNN | +7.00 | +2.04† | +7.82† | +16.16 | +2.66† | +7.14 | −1.59 | +2.47 | −0.21 | 2.10 |
| SimpleCNN | CNN | +6.77 | +1.89† | +6.68† | +16.08 | +2.93† | +6.87 | *−1.03* | +2.53 | −1.32 | 1.73 |
| EEGDiR | RetNet | +6.84 | +1.46† | +6.89† | +16.28 | +2.33† | +6.76 | −2.00 | +1.45 | −5.31 | 2.00 |
| EEGDnet | Transformer | +5.60 | +1.57† | +6.52† | +12.56 | +3.69† | +5.99 | −2.01 | +1.01 | +3.08 | 1.17 |
| DuoCL | CNN–LSTM | +5.76 | +0.98 | +3.01† | +19.12 | −2.29 | +5.32 | −5.67 | −0.16 | −11.71 | 1.74 |
| CT-DCENet | CNN–Transf. | +5.53 | +1.18† | +7.15† | +19.31 | −7.08 | +5.22 | −4.70 | −2.19 | −5.68 | 7.58 |
| ASR | Subspace | +7.26 | +1.35† | +0.90 | — | *+9.90*† | +4.85 | −2.60 | *+3.68* | — | 0.72 |
| EEGDfus | Diffusion | +2.38 | +0.55 | +6.78† | +8.75 | −3.48 | +3.00 | −2.80 | −0.69 | −4.29 | 52.55 |
| BandpassNotch | Filter | +1.64 | +0.53† | +2.90† | +4.77 | +0.44† | +2.06 | **−0.33** | +0.37 | — | *0.43* |
| WaveletBayes | Wavelet | −0.52 | −0.07 | −1.68 | +0.03 | −3.97 | −1.24 | −2.40 | −1.17 | — | **0.27** |

### Key Empirical Findings

- **No Universal Winner Across Paradigms**: All 15 deep models have positive five-dataset means under Track 2 P1, and eight improve on every dataset. `DenoFlow` leads overall (`+11.49 pp`, `4.04 ms/EEG-s`) and dominates all spatially coupled BCIs (`+12.12 pp` MI-2a, `+3.11 pp` OpenBMI, `+15.71 pp` SSVEP-Deep); compact `Diff-ADN` (`0.25M` params) ranks second overall (`+8.95 pp`, `Δ_clean = −1.28 pp`), while `MTGNet` (`+21.82 pp` Sleep) and `DenoFlow-1D` (`+11.20 pp` DEAP) lead offline slow-wave and broadband tasks.
- **EEGDfus sampling**. With the existing Track 2 checkpoints, averaging two independent 25-step stochastic DDIM draws (η = 1.0, K = 2) matches the official 50-step DDPM budget of 50 network evaluations. EEGDfus gains +3.00 pp under P1 and +4.24 pp on composite EOG+EMG, where all 15 deep models now have positive means. Its P2 mean is −0.69 pp.
- **Zero-Shot Transfer Collapses on Sleep and SSVEP**: Off-the-shelf EEGdenoiseNet weights remove physiological `0.5–4 Hz` delta waves (`Δ_clean = −46.8` to `−68.3 pp` on clean sleep PSG) and degrade `12/14` models on SSVEP-Deep. Cross-subject CleanReg fine-tuning turns all `15/15` models positive on Sleep and reduces MTGNet’s clean sleep penalty from 68.03 to 1.64 pp.
- **P2 Non-Redundancy Boundary**: Front-end denoising remains beneficial over noise-augmented (`P2`) decoders on MI, DEAP, and SSVEP—and the best P1 score exceeds the best P2 score on both MI cohorts and DEAP (the SSVEP decoder sets differ)—whereas on single-channel Sleep, `P2` alone (`63.91%`) outperforms every `P1` denoiser (`61.25%` max).
- **Waveform Fidelity Decouples From SSVEP Utility**: Across the 15 deep models, `CC` tracks downstream gain closely on Sleep, MI, and DEAP (`ρ = 0.797–0.911, all p < 0.001`), whereas on narrowband SSVEP-Deep `RRMSE` loses statistical correlation entirely (`ρ = −0.032, p = 0.909`) and `CC` weakens sharply (`ρ = +0.521, p = 0.046` across 15 models, `ρ = +0.411, p = 0.144` among the 14 channel-wise models).

Full machine-readable reference CSVs, per-artifact matrices, 10-SNR trajectories, paired bootstrap/Holm statistics, and summary report live in [`leaderboard/v21_snr10_final/`](leaderboard/v21_snr10_final/):
[`v21_summary_all.csv`](leaderboard/v21_snr10_final/v21_summary_all.csv) · [`v21_snr10_curves.csv`](leaderboard/v21_snr10_final/v21_snr10_curves.csv) · [`v21_per_artifact.csv`](leaderboard/v21_snr10_final/v21_per_artifact.csv) · [`v21_paired_stats.csv`](leaderboard/v21_snr10_final/v21_paired_stats.csv) · [`v21_signal_task_spearman.csv`](leaderboard/v21_snr10_final/v21_signal_task_spearman.csv) · [`v21_comprehensive_report.md`](leaderboard/v21_snr10_final/v21_comprehensive_report.md)

---

## Evaluate Your Own Denoiser

Benchmarking a new EEG denoiser against all 18 baselines requires **zero decoder retraining**.

### 1. Installation

```bash
git clone https://github.com/hanyilinn/TED-Bench.git
cd TED-Bench
pip install -e ".[full]"
```

*(For backward compatibility with existing scripts and manifests, the installed Python package namespace remains `mtb_eeg`.)*

To verify your installation on CPU without downloading datasets:

```bash
mtb-eeg quickstart --output runs/quickstart
```

### 2. Implement the Plugin Interface

Create a Python file (e.g., `my_denoiser.py`) exposing a class with a single `denoise` method operating on `[N_trials, N_channels, N_samples]` `float32` arrays (general-purpose blind models compared against Track 2 must ignore `artifact_type`):

```python
import numpy as np


class MyDenoiser:
    def __init__(self, checkpoint: str = "weights.pt", device: str = "cuda"):
        self.device = device
        # Load your model weights here

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: str | None = None,
        channel_names: list[str] | None = None,
        task: str | None = None,
    ) -> np.ndarray:
        """
        Args:
            x: Input EEG array of shape [N, C, T], dtype float32.
            sfreq: Sampling rate in Hz (100, 128, or 256).
            artifact_type: Ignored by blind Track 2 models (retained only for Track 1 compatibility).
            channel_names: Optional list of channel labels (length C).
            task: Optional paradigm tag ('mi', 'openbmi', 'emotion', 'sleep', 'ssvep').
        Returns:
            Denoised EEG array of identical shape [N, C, T], dtype float32.
        """
        return x.astype(np.float32, copy=False)
```

See [`examples/evaluate_custom_denoiser.py`](examples/evaluate_custom_denoiser.py) for an additional runnable example.

### 3. Run the 5-Dataset Benchmark & Aggregate

```bash
# Run your denoiser across all 5 datasets on the exact 10-point SNR (-7..+2 dB) contract
PYTHONPATH=src python3 scripts/phase9_snr10_v21/evaluate_new_denoiser.py \
    --plugin path/to/my_denoiser.py:MyDenoiser \
    --init-json '{"checkpoint": "weights.pt", "device": "cuda"}' \
    --name MyModel \
    --tasks mi,openbmi,emotion,sleep,ssvep \
    --gpu 0 \
    --out-dir runs/custom_eval/MyModel
```

Each run writes schema-compatible unit-level JSON shards and a side-by-side `custom_leaderboard_comparison.md`. To aggregate full leaderboard CSVs and unit-paired Holm–Bonferroni statistics across a run directory:

```bash
PYTHONPATH=src python3 scripts/phase9_snr10_v21/aggregate_v21_benchmark.py \
    --run-root runs/phase9_snr10_v21 \
    --out-dir leaderboard/v21_custom

PYTHONPATH=src python3 scripts/phase9_snr10_v21/compute_v21_stats.py \
    --run-root runs/phase9_snr10_v21 \
    --out-dir leaderboard/v21_custom
```

---

## Data, Checkpoints & Reproducibility

- **Third-Party Datasets**: Public cohorts (`BCIC-IV-2a`, `OpenBMI`, `Sleep-EDF-78`, `BETA-40`, `Benchmark-40`, `EEGdenoiseNet`, `PhysioNet` motion) and license-gated cohorts (`DEAP`, `MASS-SS3`) are **not redistributed** in this repository. Obtain raw recordings under their original licenses and prepare standardized caches with the repository preparation scripts.
- **Frozen Decoder Checkpoints & Split Manifests**: Frozen `P1`/`P2` decoder checkpoints, deterministic split manifests, and `80/10/10` artifact-pool indices are distributed with SHA-256 checksums. Point `MTB_EEG_WEIGHTS_ROOT` to your local checkpoint directory (or pass `--legacy-root` to `evaluate_new_denoiser.py`).
- **Full 18-Method Reproduction**: Multi-GPU launchers for the complete 3,931-shard evaluation matrix live in [`scripts/phase9_snr10_v21/`](scripts/phase9_snr10_v21/) (`run_snr10_benchmark.py`, `run_openbmi_snr10.py`, and `launch_*.sh`).

---

## Repository Structure

```text
TED-Bench/
├── assets/                          # Overview and pipeline diagrams
├── configs/                         # Benchmark protocol configurations
├── docs/                            # Protocol and evaluation framing notes
├── examples/                        # Minimal custom denoiser evaluation example
├── leaderboard/
│   └── v21_snr10_final/             # Official 100%-complete 5-dataset CSVs, stats & figures
├── scripts/
│   └── phase9_snr10_v21/            # Public plugin evaluator, 5-dataset runners & aggregators
├── src/mtb_eeg/                     # Core library: denoisers, decoders, contamination & metrics
├── tests/                           # Unit and standalone runtime tests
└── pyproject.toml                   # Package metadata and CLI entry point
```

---

## Citation

If you use TED-Bench, its frozen decoders, or the reference leaderboard in your research, please cite:

```bibtex
@article{han2026tedbench,
  author  = {Yilin Han and Aiping Liu and Heng Cui and Xun Chen},
  title   = {A Unified Task-Oriented Benchmark for Evaluating {EEG} Denoising in Downstream Decoding},
  journal = {Submitted to IEEE Transactions},
  year    = {2026},
  url     = {https://github.com/hanyilinn/TED-Bench}
}
```

## License

Code in this repository is released under the [Apache License 2.0](LICENSE). Third-party datasets remain subject to their respective licenses.
