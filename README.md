# TED-Bench

**TED-Bench: Evaluating the Effects of EEG Denoising on Downstream Decoding**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C)
[![Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-26734D)](LICENSE)
[![CPU checks](https://github.com/hanyilinn/TED-Bench/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hanyilinn/TED-Bench/actions/workflows/ci.yml)
[![Hugging Face Hub](https://img.shields.io/badge/Hugging%20Face%20Hub-Weights-FFD21E)](#pretrained-weights-on-hugging-face)

[Quickstart](#quickstart) · [Plugin guide](docs/CUSTOM_MODEL_GUIDE.md) · [Data access](docs/DATA_ACCESS.md) · [Full results](docs/REFERENCE_RESULTS.md) · [Citation](#citation)

## Overview

Does your denoiser help a decoder make better predictions? TED-Bench compares clean, contaminated and denoised versions of the same EEG trials with frozen downstream decoders. Bring a pretrained model and run zero-shot evaluation without training a classifier.

| Tasks | Cohorts | Evaluation units | Reference methods | Decoders |
|:---:|:---:|:---:|:---:|:---:|
| 4 | 6 | 203 participants or folds | 19 deep + 3 classical | 9 |

The four tasks are motor imagery, emotion recognition, sleep staging and SSVEP classification. **P1** evaluates decoders trained on clean EEG. **P2** evaluates decoders trained with noise augmentation. The comparison measures downstream gain, changes to clean EEG and signal fidelity separately.

## Quickstart

From the repository root, install the package in a Python 3.10+ environment. The synthetic checks run on CPU and need no recordings, downloaded weights or Hub account.

```sh
pip install -e ".[full]"
ted-bench quickstart
```

To exercise the complete plugin and reporting workflow in about five minutes after installation, run the example on one synthetic unit from each cohort.

```sh
ted-bench evaluate --synthetic --plugin examples/evaluate_custom_denoiser.py:MyCustomDenoiser --output runs/smoke
ted-bench report --input runs/smoke --output runs/smoke-report
```

Open `runs/smoke-report/custom_leaderboard_comparison.md`. Synthetic probes check shapes, routing and report generation. They receive no paper rank.

## Evaluate Your Own Denoiser

Save this minimal plugin as `my_model.py`. Replace the toy scaling operation with your inference code. The evaluator supplies a finite `float32` array shaped `[trials, channels, samples]`. Return the same shape, sampling rate and channel order.

```python
import numpy as np


class MyDenoiser:
    name = "MyDenoiser"

    def __init__(self):
        self.scale = np.float32(0.85)  # Load your weights here.

    def denoise(self, x, sfreq, artifact_type=None,
                channel_names=None, task=None):
        assert x.ndim == 3
        y = x * self.scale
        return np.asarray(y, dtype=np.float32)
```

For a real run, obtain the [licensed inputs and verified artifact banks](docs/DATA_ACCESS.md). Download the [frozen decoders](#pretrained-weights-on-hugging-face) for your cohort.

```sh
# 1. Prepare the recordings and noise sources
ted-bench prepare bcic_iv_2a
ted-bench prepare artifacts

# 2. Download 1.45 MB of frozen motor imagery decoders
ted-bench download --decoders --cohort bcic_iv_2a

# 3. Evaluate all nine participants
ted-bench evaluate --plugin my_model.py:MyDenoiser --cohort bcic_iv_2a --mode zeroshot --track blind --decoders p1,p2 --output runs/my-mi

# 4. Compare with the reference scores
ted-bench report --input runs/my-mi --output runs/my-mi-report
```

| Setting | What the plugin receives |
|---|---|
| Zero-shot · Blind (default) | Fixed weights and `artifact_type=None` on every call |
| Zero-shot · Oracle | The artifact class on contaminated trials only |
| Track 2 · `--mode track2-finetune` | A separate training partition through `fit` before held-out evaluation |

Use `--cohort all` once you have prepared all six cohorts. The [plugin guide](docs/CUSTOM_MODEL_GUIDE.md) explains the transfer splits, fitting hook and ranking rules. Track 2 plugins control their own optimization, so their ranks are reference comparisons.

## Datasets & Artifacts

Keep your data outside Git. The default home is `~/.ted-bench`. Set `TED_BENCH_HOME` to use a different location. Follow the [data access guide](docs/DATA_ACCESS.md) for directory layouts, preparation commands and citations.

| Cohort | Official source | Units | Decoder files | Download (decimal MB) |
|---|---|---:|---:|---:|
| bcic_iv_2a | [BCI Competition IV 2a](https://bbci.de/competition/iv/) | 9 | 36 | 1.45 |
| openbmi | [OpenBMI GigaDB](https://doi.org/10.5524/100542) | 54 | 216 | 7.89 |
| deap | [DEAP paper](https://doi.org/10.1109/T-AFFC.2011.15) · [Request access](docs/DATA_ACCESS.md#deap-access) | 20 | 2,400 | 825.76 |
| mass_ss3 | [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/) → [MASS SS3](https://ceams-carsm.ca/en/MASS/), apply for MASS access | 15 folds | 60 | 4,816.87 |
| ssvep_benchmark | [Benchmark-40](https://bci.med.tsinghua.edu.cn/download.html) | 35 | 105 | 871.79 |
| ssvep_beta | [BETA-40](https://bci.med.tsinghua.edu.cn/download.html) | 70 | 210 | 1,743.58 |

| Artifact | Source |
|---|---|
| EOG, EMG | [EEGdenoiseNet](https://github.com/ncclabsustech/EEGdenoiseNet) |
| ECG | [MIT-BIH Arrhythmia Database 1.0.0](https://physionet.org/content/mitdb/1.0.0/) |
| Motion | [PhysioNet 1.0.0](https://physionet.org/content/motion-artifact/1.0.0/), Sweeney et al., IEEE TITB 2012. Filtering follows Dora and Holcman, IEEE TNSRE 2022. |

The format and split checks are documented in [cache validation](docs/cache_validation.md). Raw GDF/EDF parity remains unverified. ECG window selection and motion polarity/order cannot be established from the raw sources alone. Official evaluation requires all four audited bank hashes. Experimental reconstruction has a separate cache.

## Pretrained Weights on Hugging Face

The three public Hugging Face repositories contain 3,525 checkpoints. Each file has a pinned SHA-256 digest. Select one cohort for a custom run. Baseline weights are optional.

| Repository | Files | GiB | Selection |
|---|---:|---:|---|
| [`hhhhuyslc/TED-Bench-decoders`](https://huggingface.co/hhhhuyslc/TED-Bench-decoders) | 3,027 | 7.70 | cohort |
| [`hhhhuyslc/TED-Bench-baselines-pretrained`](https://huggingface.co/hhhhuyslc/TED-Bench-baselines-pretrained) | 80 | 3.30 | model |
| [`hhhhuyslc/TED-Bench-baselines-finetuned`](https://huggingface.co/hhhhuyslc/TED-Bench-baselines-finetuned) | 418 | 18.17 | cohort and model |

```sh
ted-bench download --baselines-pretrained --models SimpleCNN,DenoiseMamba
ted-bench download --baselines-finetuned --cohort bcic_iv_2a --models SimpleCNN
ted-bench download --verify
```

Use `ted-bench download --all` for all 3,525 files (31,326,026,170 bytes, plus local cache). See the [checksum lists](docs/HF_RELEASE.md#published-weights) for the full inventory. `--verify` checks installed weights offline against the bundled hashes. Only deserialize checkpoints from a trusted source. See the [release procedure](docs/HF_RELEASE.md).

## Reference Benchmark Results

**Track 2 fine-tuned + classical baselines.** For each decoder protocol, the table shows the top three methods by mean within-cohort rank across the six-cohort panel. The default Zero-Shot Blind evaluation has [separate reference results](docs/REFERENCE_RESULTS.md#cohort-comparisons). Task utility gain (TUG) is the change from noisy to denoised performance in percentage points. Clean-gap recovery (CGR) measures the fraction of the clean-to-noisy gap recovered.

| Protocol | Method | Mean rank ↓ | Mean TUG (pp) ↑ | Mean CGR (%) ↑ |
|---|---|---:|---:|---:|
| P1 | MSTPNet | 3.50 | 9.43 | 44.66 |
| P1 | Diff_ADN | 4.17 | 9.35 | 45.32 |
| P1 | ASNet | 5.83 | 8.58 | 40.33 |
| P2 | MSTPNet | 4.83 | 3.24 | 38.64 |
| P2 | Diff_ADN | 5.17 | 4.12 | 42.35 |
| P2 | ASNet | 6.67 | 2.57 | 34.69 |

The [complete tables](docs/REFERENCE_RESULTS.md) compare all 22 methods, show missing results explicitly and separate Blind, Oracle and fine-tuned results. Classical baselines cover four or five cohorts. All 19 fine-tuned models cover six.

## Citation

Please cite the [submitted manuscript](CITATION.cff) and the datasets and methods used in your study.

```bibtex
@unpublished{han_ted_bench,
  title  = {{TED-Bench}: Evaluating the Effects of {EEG} Denoising on Downstream Decoding},
  author = {Han, Yilin and Liu, Aiping and Cui, Heng and Yin, Jin and Chen, Xun},
  note   = {Submitted to IEEE Journal of Biomedical and Health Informatics},
  url    = {https://github.com/hanyilinn/TED-Bench}
}
```

## License

TED-Bench is distributed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attribution. Dataset access agreements and upstream terms still apply. Do not redistribute EEG recordings or artifact banks.

For existing integrations, the Python import remains `mtb_eeg` and `mtb-eeg` remains a CLI alias.
