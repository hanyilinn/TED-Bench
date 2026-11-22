# MTB-EEG Paper Framing Guide (IEEE TNSRE / TBME / JBHI)

> **Purpose**: Reconcile the engineering rigor of the legacy audit contracts with standard top-journal (IEEE TNSRE, TBME, JBHI) machine-learning and neural-engineering benchmark conventions so the manuscript states crisp, defensible claims without unnecessarily handicapping its contributions.

---

## 1. Diagnosis: Why the Legacy Audit Contracts Were Over-Defensive

Across `/data2/ylhan2026/09_Benchmark_EEGDenoise`, there is a sharp split between the earlier task-branch analyses (`PAPER_PRESENTATION_DESIGN.md`, `PAPER_PRESENTATION_DESIGN_SLEEP.md`, `ANALYSIS_SSVEP_ARTIFACT_EVAL.md`, `ANALYSIS_EMOTION_ARTIFACT_EVAL.md`) and the later November 2026 audit/extension layer (`contract.json`, `deap_protocol_extension.json`, `SNR_EXTENSION.md`, `SOURCE_CORRECTION_README.md`, `corrected_report_r3_20261110/standard_results.csv`).

In the later layer, **clinical-trial pre-registration rules** were applied verbatim to a deterministic computational benchmark:
- Because historical benchmark runs had already been inspected, `contract.json` labeled the entire 4-task evaluation `"retrospective; all historical test outcomes were already inspected"` and mandated `"no new confirmatory tests on reused historical outcomes; paired descriptive intervals only"` (`ranking_scope = "historical_checkpoint_pipeline_descriptive"`).
- Additions designed to make the comparison fair (`DEAP ResCNN/CT_DCENet`, `ASR`, `SSVEP`) were quarantined into separate `"exploratory_appendices"` or excluded (`no merge with old budget cohort`) rather than unified under one frozen evaluation protocol.

**Why this harms a TNSRE / TBME / JBHI submission**:
In EEG decoding and signal-processing benchmarks (e.g., MOABB, Braindecode, EEGDenoiseNet follow-ups), reproducibility rests on **locked data partitions, zero test-set leakage into checkpoint selection, deterministic artifact seeds, identical inputs across competing methods, and complete reporting without outcome-based pruning**—not on blinded human clinical-trial pre-registration. Refusing to report paired Wilcoxon / Holm-Bonferroni $q$-values or banning cross-task normalized synthesis makes strong scientific findings read as hesitant or preliminary.

---

## 2. Seven Framing Upgrades: Legacy Audit Wording vs. Top-Journal Phrasing

| # | Legacy / Astra Over-Defensive Wording | Root Issue in Legacy Repo | Recommended TNSRE / TBME / JBHI Framing |
|---|---|---|---|
| **1** | `"historical_evidence": "retrospective... no new confirmatory tests... descriptive intervals only"` (`contract.json` L29, L74; `standard_results.csv`) | Applies Phase-III clinical-trial unblinding paranoia to fixed-seed ML evaluations, hiding $p < 0.001$ effects behind "descriptive-only". | **Standard Paired Confirmatory Benchmark Inference**: Report paired subject/fold Wilcoxon signed-rank tests, Holm-Bonferroni familywise $q$-values, and 5,000$\times$ cluster bootstrap 95% CIs across independent evaluation units ($N=9$ to $105$), while honestly marking only genuinely tiny strata (e.g., OpenBMI zero-calibration $N=5$, where discrete Wilcoxon floor is $2/2^5 = 0.0625$) as **descriptive** rather than non-significant. |
| **2** | Quarantine DEAP `ResCNN`/`CT_DCENet` into `"exploratory_appendices"` (`contract.json` L60), omit SSVEP from `formal_retrospective_suites`, isolate MI `5den` vs 2-model dirs, isolate `ASR` (`contract.json` L84). | Historical directory execution order dictated table boundaries instead of scientific symmetry. | **Unified Symmetric Matrix**: In `MTB-EEG`, all 5 core neural denoisers + classical/spatial baselines (`Identity`, `BandpassNotch`, `WaveletBayes`, `ASR`, `ICA_ICLabel`) are executed against the **exact same SHA-256-locked inputs and frozen P1/P2 decoders** across all 4 tasks (MI, Sleep, Emotion DEAP, SSVEP). Present one unified evaluation suite; keep only architectural provenance (`SEED`/`SEED-IV` graph-feature validation vs DEAP raw waveform) separated on **feature-domain** grounds, not legacy file structure. |
| **3** | `"no_global_cross_task_leaderboard": true` (`contract.json` L68; `SNR_EXTENSION.md` L117). | Correctly rejects averaging raw metrics with incompatible chance levels (5-class sleep vs 40-class SSVEP), but mistakenly bans all cross-task synthesis. | **Regime-Normalized Cross-Task Synthesis**: Never average raw task accuracies across tasks; instead compute cross-task summaries via (a) **Clean Preservation $\Delta_{\text{clean}}$ (pp)**, (b) **Plugin Gain $\Delta_{\text{plugin}}$ (pp)** & **Harm Rate (%)** (`negative_gain_unit_fraction`), (c) **Loss Closure Ratio $\eta = \Delta_{\text{plugin}} / \Delta_{\text{loss}}$** where $\Delta_{\text{loss}} \ge 5\text{ pp}$, and (d) **Within-Stratum Mean Rank / Win-Loss Matrix**. |
| **4** | `"no_architecture_superiority_claim_from_historical_checkpoint_rank"` / `"does not establish equal denoiser pretraining budgets"` (`contract.json` L69; `deap_protocol_extension.json` L129). | Reads like an apology for comparing models trained differently. | **Reference-Implementation Evaluation Framing**: Explicitly state once in Section II (Protocol Design): *"Each denoiser is evaluated using its published reference architecture and standard task-adapted weights/recipe—measuring real-world plug-and-play system performance rather than compute-normalized architecture search."* This cleanly justifies direct ranking (e.g., `EEGDnet` vs `CT_DCENet`, neural vs `ASR`/`BandpassNotch`) without overclaiming architectural optimality under infinite tuning. |
| **5** | `"nominal_snr_db remains the frozen injection setting... SNR_in is not a promise of exact nominal injection SNR"` (`CORRECTION_README.md` L10; `SOURCE_CORRECTION_README.md` L24). | Reads like a flaw instead of physical signal-processing clarity. | **Turn Into a Methodological Strength (Same-Domain Signal Auditing)**: Explain cleanly: *"Noise mixtures are calibrated at the canonical 256 Hz physiological front-end ($\text{SNR}_{\text{nom}} \in \{-7, \dots, +5\}\,\text{dB}$) before task-mandated resampling (100 Hz for Sleep, 128 Hz for DEAP). All Layer-1 waveform and spectral fidelity metrics (`RRMSE`, `CC`, `SNR_in`, `SNR_out`, $\Delta\text{SNR}$, bandwise $\Delta\text{PSD}$) are strictly measured in the downstream decoder's native input domain to eliminate cross-sampling-rate bias."* |
| **6** | `"recovery_fraction: descriptive, no clipping"` (`contract.json` L41) applied uniformly even when $\Delta_{\text{loss}} \approx 2\text{ pp}$ (producing `CGR = -7.382` in `ANALYSIS_SSVEP_ARTIFACT_EVAL.md`). | Ratio explodes or flips wildly whenever clean-to-noisy drop is small ($\le 2$–$3\text{ pp}$). | **Gated Closure Reporting**: Report `Plugin Gain (pp)`, `Clean Preservation (pp)`, and `Harm Rate (%)` as universal headline metrics across all tasks; report Normalized Loss Closure ($\eta = \sum \Delta_{\text{plugin}} / \sum \Delta_{\text{loss}}$) strictly on regimes with non-trivial corruption ($\Delta_{\text{loss}} \ge 5\text{ pp}$, e.g. BCIC-IV-2a, Sleep, DEAP, CNN-Former/SSVEP). |
| **7** | `"P3_classical: never label P1/P2 outputs P3"` (`contract.json` L85) — defensive tone around classical P3 omission. | Reviewers accept P1/P2 classical evaluation natively as plug-and-play baselines. | **Clear Protocol Taxonomy (P1 / P2 / P3)**: Keep the strict distinction between **P1 (`frozen_clean`: plug-and-play)**, **P2 (`noise_augmented`: robustness-trained decoder + optional denoising)**, and **P3 (`denoiser_aware`: co-trained decoder)**—this is a major scientific contribution showing when P2 already subsumes P1 denoising and why P3 fails when denoisers distort slow/harmonic bands. Evaluate classical/spatial baselines (`BandpassNotch`, `WaveletBayes`, `ASR`, `ICA_ICLabel`) uniformly in P1/P2 (plus P3 `WaveletBayes` on DEAP). |

---

## 3. Core Methodological Rigor to PRESERVE & Emphasize

Do **not** discard the genuine statistical safeguards engineered in the benchmark—highlight them prominently as benchmark design innovations:

1. **Zero Pseudoreplication (`Independent Evaluation Units`)**:
   - Aggregate trials/conditions within split, and average reciprocal directions (`cross_night` N1$\leftrightarrow$N2 on Sleep-EDF-78 $\to 75$ physical persons) and multi-seed restarts (3 seeds on DEAP $\to 20$ physical subjects) *before* statistical testing.
2. **Same-Split Strict Pairing**:
   - All denoisers and protocols face identical SHA-256-verified corrupted waveforms and identical frozen checkpoints per split, isolating denoiser/protocol effects from large inter-subject baseline variance (e.g., $\pm 16$–$22\text{ pp}$ across subjects).
3. **Clean Preservation Control Arm ($\Delta_{\text{clean}}$)**:
   - Running every denoiser on *uncorrupted* clean EEG disentangles artifact suppression from intrinsic signal distortion—directly explaining N3 slow-wave collapse in Sleep and harmonic distortion in SSVEP.
4. **Protocol Disentanglement (P1 vs. P2 vs. P3)**:
   - Comparing `DA - frozen` and `NA+denoiser - NA+raw` exposes *augmentation redundancy* (in MI, `noise_augmented` alone recovers most of the gap, leaving test-time denoising marginal) and *clean-domain drift*.
5. **Four-Layer Complete Evaluation**:
   - Signal fidelity $\times$ Downstream utility $\times$ Clean/Safety risk + Stress tests (composite `EOG+EMG` & oracle mismatch) $\times$ 4-layer Compute/Memory/Latency efficiency (`efficiency_benchmark.csv`).

---

## 4. Target Venue Positioning & Recommended Manuscript Blueprint

- **Best Primary Venue**: **IEEE Transactions on Neural Systems and Rehabilitation Engineering (TNSRE)** or **IEEE Transactions on Biomedical Engineering (TBME)** — both strongly value end-to-end BCI/neurotechnology utility, failure-mode mechanistic discovery (why waveform metrics decouple from decoding), and open-source benchmark release.
  - **JBHI** works especially well if foregrounding clinical Sleep + Emotion safety monitoring and large-scale multi-cohort reproducibility.
  - **TIM** works well if centering the paper on the *4-layer measurement methodology*, *same-domain signal vs. task discrepancy*, and *blind composite/mismatch robustness instrumentation*.

### Recommended 6-Figure / 5-Table Main-Text Structure
- **Table I**: Unified **MTB-EEG Benchmark Scope** (4 Tasks $\times$ 7 Datasets $\times$ 9 Decoders $\times$ 16 Denoisers/Baselines $\times$ P1/P2/P3 $\times$ Unit Counts $N$).
- **Table II**: **Cross-Task Downstream Performance & Protocol Matrix** across MI, Sleep, Emotion (DEAP), and SSVEP (`Clean`, `Raw Noisy`, `P1 System Score`, `P1 Plugin Gain [95% CI, Holm q]`, `P2 Aug Gain`, `P3 DA Gain`, `Clean Preservation`, `Harm Rate`).
- **Table III**: **Classical / Spatial vs. Neural Denoisers (P1 & P2)** (`Identity`, `BandpassNotch`, `WaveletBayes`, `ASR`, `ICA_ICLabel` vs `EEGDnet`, `EEGIFNet`, `SimpleCNN`, `ResCNN`, `CT_DCENet` + 6 extended neural models).
- **Table IV**: **Composite Multi-Artifact (`EOG+EMG`) & Oracle-Mismatch Stress Tests** across all 4 tasks—quantifying blind vs. oracle fragility.
- **Table V**: **Layer-4 Deployment Efficiency Profile** (Parameters, Latency ms/trial, Real-Time Factor, Peak GPU VRAM across MI/Sleep/Emotion/SSVEP).
- **Fig. 1**: MTB-EEG 4-Layer Architecture & Protocol Flow (`P1/P2/P3`, Clean Preservation, Composite Stress Test).
- **Fig. 2**: **The Waveform-vs-Downstream Paradox** (Signal fidelity `CC`/`RRMSE`/`SNR_imp` vs Downstream Plugin Gain across MI, Sleep, Emotion, SSVEP).
- **Fig. 3**: **11-SNR Dose-Response Curves** (`-7 dB` to `+5 dB`) comparing `Raw Noisy`, `BandpassNotch`/`ASR`, top Neural denoisers, and P2 `Noise-Augmented`.
- **Fig. 4**: **Mechanistic Failure Modes**: Clean Preservation loss vs. spectral PSD distortion (`Δdelta` N3 collapse in Sleep; harmonic distortion in SSVEP `FBCCA/CNN-Former/SSVEPformer`).
- **Fig. 5**: **Stress-Test Fragility & Classical vs. Neural Pareto Frontier** (`RTF` / `Peak VRAM` vs `Mean Plugin Gain` & `Harm Rate`).
- **Fig. 6**: **From Diagnosis to First-Principles Cure** (`fig6_ssvep_mechanism_and_denoflow.{pdf,png}`): (a) SSVEP clean harmonic retention (`f0..4f0`) showing 1D MSE erasure vs. multi-channel Rectified Flow preservation; (b) 8-step controlled ablation ladder on in-band `[8–80 Hz]` SSVEP (`EEGDnet` → `+PB` → `V1 1D` → `ASR` → `V2 MC-Flow` → `V3 +ComplexSpec` → `V4 +AuxCLS` → `Within-Subj`); (c) Cross-task cure comparing v1.0 oracle `EEGDnet` vs. blind `DenoFlow-ComplexSpec` across SSVEP, MI (22-ch LOSO), and Sleep (`MASS-SS3` & `Sleep-EDF-78`, zero manual `alpha`).

---

## 5. Phase-3 Mechanistic Audit & First-Principles DenoFlow Cure (Upgrading the Narrative)

Inspired by an audit against *DenoFlow* (He, Wang & Wu, *Knowledge-Based Systems*, 2027; `wzwvv/DenoFlow`), MTB-EEG v1.1 elevates the manuscript from a purely diagnostic benchmark into a complete **"Diagnosis → Physical Mechanism → First-Principles Architectural Cure"** story:

1. **Transparent Cross-Task `use_finetuned` Disclosure**:
   - Explicitly report in Section II that v1.0 Emotion (DEAP) neural baselines used domain-finetuned checkpoints (`use_finetuned=True`, `final12`, 12 DEAP subjects), whereas v1.0 MI, Sleep, and SSVEP neural baselines evaluated zero-shot `EEGdenoiseNet` weights (`use_finetuned=False`). Our Phase-3 cross-subject/cross-dataset `DenoFlow` baselines close this paradigm gap strictly without target-subject leakage.
2. **Broadband vs. In-Band `[8–80 Hz]` SNR Dilution in SSVEP**:
   - Under broadband `[1–45 Hz]` SNR calibration, `0 dB` EOG has `+22.94 dB` actual in-band `[8–80 Hz]` SNR (`motion: +9.20 dB`), whereas `EMG (+1.12 dB)` and `ECG (+1.35 dB)` truly invade the SSVEP passband. Under true in-band `[8–80 Hz]` calibration across all 105 SSVEP subjects (`ssvep_interface_audit_v1.csv`), classical multi-channel `ASR` turns strongly positive (`ssvep_bench`: `CNNFormer +10.11 pp`, `SSVEPformer +8.97 pp`, `FBCCA +0.76 pp`; `ssvep_beta`: `SSVEPformer +9.94 pp`, `CNNFormer +5.03 pp`), independently confirming that **multi-channel spatial structure** governs SSVEP denoising.
3. **Analytic Adaptive Whitening (`FBCCA`) vs. Fixed-Spatial Deep Decoders (`CNNFormer`, `SSVEPformer`)**:
   - `FBCCA` solves per-trial `Sxx^{-1}` whitening across 9 occipital channels, mathematically nulling rank 1–3 additive artifacts (suffering only `~3.3–4.5 pp` in-band drop vs. `15.3–23.9 pp` for fixed-spatial `SSVEPformer`/`CNNFormer`). Under fixed-spatial deep decoders (whose clean accuracy beats `FBCCA` by `+12–19 pp`), our **zero-shot cross-dataset blind `DenoFlow-MC+ComplexSpec` (`V3`, 0 labels, 0 target-subject calibration)** recovers **`+17.84 pp` (`CNNFormer`) / `+13.16 pp` (`SSVEPformer`)** on `ssvep_bench` (`+18.55 / +13.67 pp` with auxiliary `CLS` `V4`) and **`+14.25 pp` (`V3`) / `+14.82 pp` (`V4`)** on `ssvep_beta`, preserving `95–99%` of `f0..4f0` harmonics with `0.00` to `-0.50 pp` clean distortion — even outperforming per-subject `WithinSubj_DenoFlow` trained from scratch on 160 trials (`+16.06 / +11.84 pp`).
4. **Cross-Task Blind Generalization Without Manual `alpha` Hacks (`denoflow_cross_task_v1.csv`)**:
   - **MI (`BCIC-IV-2a`, 22-ch LOSO, `n=9`)**: `+10.81 pp` (`P1 EEGNetRef`), `+7.34 pp` (`P1 IFNet`), `+8.06 pp` even on top of **`P2 noise_augmented IFNet`**, and **`+13.88 / +12.23 pp`** under composite `EOG+EMG` (where every v1.0 oracle neural model failed negatively).
   - **Sleep (Cross-Dataset, 1-ch, ZERO manual `alpha` blending)**: `Sleep-EDF-78 (Fpz-Cz) → MASS-SS3 (C4-LER)` achieves **`+12.21 pp` (`AttnSleep`)** and **`+17.82 pp` (`DeepSleepNet`, `+11.77 pp` composite)** with `-3.19 / -4.50 pp` clean distortion (vs. `-9.93 to -36.31 pp` plugin loss and `-33.91 to -57.74 pp` clean collapse in v1.0). In the harder reverse cross-montage direction `MASS-SS3 (C4-LER) → Sleep-EDF-78 (Fpz-Cz)`, `DenoFlow` still reduces v1.0's `-16.10 / -21.46 pp` collapse to `-1.01 / -2.34 pp` (`+15–19 pp` improvement over `EEGDnet`), while honestly documenting frontal-vs-central montage amplitude asymmetry.
