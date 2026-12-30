# TED-Bench v3.0

**A Unified Task-Oriented Benchmark for Evaluating EEG Denoising in Downstream Decoding**

Test whether your denoiser improves a frozen downstream decoder and how much it changes clean EEG. Bring a pretrained plugin for zero-shot evaluation. No decoder training is required.

**4 tasks · 6 cohorts · 203 evaluation units · 22 methods · 9 decoders · [Apache-2.0](LICENSE)**

[Protocol](configs/protocol_v3.yaml) · [Plugin guide](docs/CUSTOM_MODEL_GUIDE.md) · [Data access](docs/DATA_ACCESS.md) · [Paper tables](leaderboard/v30_paper/README_v30.md) · [Citation](CITATION.cff)

## Five-minute quickstart

Use Python 3.10+ and PyTorch 2.1+. Run from the repository root in a virtual environment. Installation time depends on the PyTorch wheel and your connection.

```sh
pip install -e ".[full]"
ted-bench --version
ted-bench quickstart
ted-bench evaluate --synthetic --plugin examples/evaluate_custom_denoiser.py:MyCustomDenoiser --output runs/smoke
ted-bench report --input runs/smoke --output runs/smoke-report
```

Open `runs/smoke-report/custom_leaderboard_comparison.md`. The first command after installation checks the CLI. Quickstart generates a small four-task benchmark. The plugin smoke test uses one unit from each cohort and deterministic synthetic probes. It requires no recordings, Hub access or trained weights. Synthetic runs have no paper rank.

## Evaluate your model

Save the following as `my_model.py` and replace the example operation with inference from your own checkpoint.

```python
import numpy as np
from mtb_eeg import BaseDenoiser

class MyDenoiser(BaseDenoiser):
    name = "MyDenoiser"
    mode = "blind"

    def __init__(self):
        self.scale = np.float32(0.85)

    def denoise(self, x, sfreq, artifact_type=None,
                channel_names=None, task=None):
        assert x.ndim == 3
        y = x * self.scale
        return np.asarray(y, dtype=np.float32)
```

For a real BCIC-IV-2a run, obtain the [licensed inputs](docs/DATA_ACCESS.md) first. The download step depends on the publication of the planned Hub repositories. Their public availability has not yet been verified.

```sh
# 1. Prepare the cohort and verified artifact banks
ted-bench prepare bcic_iv_2a
ted-bench prepare artifacts

# 2. Install just the frozen decoders for this cohort
ted-bench download --decoders --cohort bcic_iv_2a

# 3. Run both decoder protocols on nine participants
ted-bench evaluate --plugin my_model.py:MyDenoiser --cohort bcic_iv_2a --mode zeroshot --track blind --decoders p1,p2 --output runs/my-mi

# 4. Compare with available v3 reference results
ted-bench report --input runs/my-mi --output runs/my-mi-report
```

Use `--cohort all` after preparing all datasets and downloading all decoders. **Blind** passes `artifact_type=None` on every call. **Oracle** exposes the artifact name on contaminated trials. The optional `--mode track2-finetune` calls a plugin's fit hook on separate training subjects or a source dataset. It shares the paper's transfer splits. The plugin controls optimization, so this is a separate reference comparison. See the [example](examples/evaluate_custom_denoiser.py) and [guide](docs/CUSTOM_MODEL_GUIDE.md).

## Data and decoder downloads

Set `TED_BENCH_HOME` outside this checkout. The default is `~/.ted-bench`. Never commit, upload or redistribute raw EEG or artifact arrays. See [data layout, citations and access requirements](docs/DATA_ACCESS.md).

| Cohort | Official source | Units | Decoder files | Download (decimal MB) |
|---|---|---:|---:|---:|
| bcic_iv_2a | [BCI Competition IV 2a](https://bbci.de/competition/iv/) | 9 | 36 | 1.45 |
| openbmi | [OpenBMI GigaDB](https://doi.org/10.5524/100542) | 54 | 216 | 7.89 |
| deap | [DEAP](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/), individual application required | 20 | 2,400 | 825.76 |
| mass_ss3 | [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/) → [MASS SS3](https://ceams-carsm.ca/en/MASS/), apply for MASS access | 15 folds | 60 | 4,816.87 |
| ssvep_benchmark | [Benchmark-40](https://bci.med.tsinghua.edu.cn/download.html) | 35 | 105 | 871.79 |
| ssvep_beta | [BETA-40](https://bci.med.tsinghua.edu.cn/download.html) | 70 | 210 | 1,743.58 |

| Artifact | Source |
|---|---|
| EOG, EMG | [EEGdenoiseNet](https://github.com/ncclabsustech/EEGdenoiseNet) |
| ECG | [MIT-BIH Arrhythmia Database 1.0.0](https://physionet.org/content/mitdb/1.0.0/) |
| Motion | [PhysioNet 1.0.0](https://physionet.org/content/motion-artifact/1.0.0/), Sweeney et al., IEEE TITB 2012. Filtering follows Dora and Holcman, IEEE TNSRE 2022. |

The format and split checks are documented in [cache validation](docs/cache_validation.md). Raw GDF/EDF parity remains unverified. ECG window selection and motion polarity/order cannot be established from the raw sources alone. Official evaluation requires all four audited bank hashes. Experimental reconstruction has a separate cache.

### Planned Hugging Face weight inventory

| Repository | Files | GiB | Selection |
|---|---:|---:|---|
| `hanyilinn/TED-Bench-decoders` | 3,027 | 7.70 | cohort |
| `hanyilinn/TED-Bench-baselines-pretrained` | 80 | 3.30 | model |
| `hanyilinn/TED-Bench-baselines-finetuned` | 418 | 18.17 | cohort and model |

```sh
ted-bench download --baselines-pretrained --models SimpleCNN,DenoiseMamba
ted-bench download --baselines-finetuned --cohort bcic_iv_2a --models SimpleCNN
ted-bench download --verify
```

Use `--all` for all three repositories (29.17 GiB of weights, plus local download cache). `--verify` checks installed files offline against saved SHA-256 receipts. Use a trusted Hub endpoint. Pickle and PyTorch checkpoints can execute code when loaded. [Maintainer release procedure](docs/HF_RELEASE.md).

## Paper snapshot

Top three by average within-cohort rank over the six-cohort Track 2 + classical comparison, taken from [v30_rank_cgr.csv](leaderboard/v30_paper/v30_rank_cgr.csv), rows tagged `main6`. TUG is the paired change in downstream score in percentage points. CGR is the fraction of the clean-to-noisy gap recovered. Scores below are rounded for display.

| Protocol | Method | Mean rank ↓ | Mean TUG (pp) ↑ | Mean CGR (%) ↑ |
|---|---|---:|---:|---:|
| P1 | MSTPNet | 3.50 | 9.43 | 44.66 |
| P1 | Diff_ADN | 4.17 | 9.35 | 45.32 |
| P1 | ASNet | 5.83 | 8.58 | 40.33 |
| P2 | MSTPNet | 4.83 | 3.24 | 38.64 |
| P2 | Diff_ADN | 5.17 | 4.12 | 42.35 |
| P2 | ASNet | 6.67 | 2.57 | 34.69 |

P1 uses clean-trained decoders and P2 uses noise-augmented decoders. Coverage differs by track. The report keeps missing reference cells empty. DenoFlow, E4D and TaskEEGDiT are excluded. EEGDfus is excluded from matched Blind comparisons.

## Development and attribution

Install `pip install -e ".[dev]"`, then run `python -m pytest -q tests` and `python scripts/check_release.py`. The six historical parity tests require an independent reference setup. The Python package remains `mtb_eeg` and the `mtb-eeg` CLI alias remains available for existing integrations.

See [NOTICE](NOTICE) for third-party attributions. Dataset access agreements and upstream software terms remain applicable. Cite the [submitted manuscript](CITATION.cff) and the datasets and models you use.
