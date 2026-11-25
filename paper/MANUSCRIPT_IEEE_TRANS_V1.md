# When Waveform Reconstruction Lies to Downstream Decoding: Multi-Task Benchmarking, Proxy Failure Modes, and Regime-Specialized EEG Artifact Removal

**MTB-EEG Benchmark Consortium**  
*Formatted for IEEE Transactions on Neural Systems and Rehabilitation Engineering (IEEE TNSRE) — Post-Simulated-Peer-Review Revision v1*

---

## Abstract

Deep electroencephalography (EEG) artifact-removal models are predominantly developed and ranked on single-channel synthetic waveform reconstruction metrics—such as relative root-mean-square error (RRMSE), correlation coefficient (CC), and signal-to-noise ratio improvement ($\Delta\text{SNR}$)—without testing whether denoising actually helps downstream clinical or brain–computer interface (BCI) decoders. We present **MTB-EEG**, a leakage-safe, four-layer multi-task benchmark spanning **1,168,508** unit-paired baseline evaluation cells (plus 985 cross-subject/cross-dataset mechanistic, proxy-audit, and factorial shards) across four distinct physiological regimes—motor imagery (MI), sleep staging, emotion recognition, and steady-state visual evoked potentials (SSVEP)—covering 7 public datasets, 9 frozen/co-trained decoders, 4 held-out artifact families, 11 SNRs, 3 deployment protocols, and 18 classical, spatial, and neural denoisers. MTB-EEG uncovers four foundational findings. First, waveform fidelity frequently decouples from—and in generic sleep staging ($-8.40$ to $-24.48\text{ pp}$) and SSVEP ($-3.06$ to $-29.46\text{ pp}$) actively harms—plug-and-play decoding due to $1/f$ spectral bias, clean-signal neural theft, and spatial covariance distortion, whereas blind spatial Artifact Subspace Reconstruction (`ASR`, $+2.47\text{ pp}$) and passband filtering remain positive under composite multi-artifact (`EOG+EMG`) stress where every oracle single-artifact neural baseline turns negative. Second, auditing concurrent removal-faithfulness frameworks (*TriX-EEG*) across all four tasks shows that composite faithfulness (`FS`) collapses outside MI ($\rho=+0.024$ to $+0.449$ in Sleep and SSVEP), while we prove and correct a sign-flip pathology in black-box Band Artifact Consistency (`BAC`) that inverts correlation on DEAP from $\rho=-0.500$ to $+0.976$, and introduce complex-spectral **Task-Band Conditional Neural Leakage ($\text{CNL}_b$)** ($\rho=+0.926$ to $+0.976$). Third, a head-to-head zero-subject-leakage comparison and $2\times 2$ factorial ablation between multi-channel rectified flow (`DenoFlow-MC+ComplexSpec`) and single-channel 6-band routing (`BandRouteNet`) reveals a sharp **physiological regime split**: multi-channel spatial flow dominates spatially coupled, phase-locked SSVEP ($+14.27/+9.85\text{ pp}$ vs. $+0.36/+1.05\text{ pp}$ at Core-3-SNR, $p=2.9\times 10^{-10}$; $+17.84/+13.16\text{ pp}$ across 4 SNRs) and 22-channel MI ($+10.81/+7.34\text{ pp}$, composite $+13.88/+12.23\text{ pp}$, $p\le 7.8\times 10^{-3}$) at $6.3\text{–}18.5\times$ lower multi-channel latency ($56.7$ vs. $699.6\text{ ms}$ on 28-ch DEAP), whereas 6-band temporal routing excels on single-channel sleep staging ($+13.97/+20.13\text{ pp}$ on MASS-SS3; $+2.83/+8.37\text{ pp}$ cross-montage on Sleep-EDF-78) and 4 s broadband DEAP emotion decoding ($+8.50\text{ pp}$, composite $+10.24\text{ pp}$, $p\le 5.9\times 10^{-4}$). No single denoiser or scalar signal proxy suffices across EEG regimes, establishing multi-task downstream evaluation as indispensable.

**Index Terms** — Electroencephalography (EEG), artifact removal, benchmark, brain–computer interface (BCI), motor imagery, sleep staging, SSVEP, emotion recognition, rectified flow, explainable evaluation.

---

## I. Introduction

Scalp electroencephalography (EEG) provides noninvasive millisecond-resolution access to cortical dynamics across clinical neurodiagnostics and brain–computer interfaces (BCIs), yet recordings outside shielded laboratories are pervasively contaminated by ocular (EOG), myogenic (EMG), cardiac (ECG), and motion artifacts whose amplitudes often exceed underlying neural oscillations by an order of magnitude [1]–[3]. Following the release of paired semi-synthetic benchmarks such as EEGDenoiseNet [4], dozens of deep 1D convolutional, recurrent, transformer, hybrid time–frequency, diffusion, and flow-matching architectures have reported rapid gains in waveform reconstruction [5]–[12].

Despite impressive waveform correlation coefficients ($\text{CC} > 0.90$) and signal-to-noise ratio improvements ($\Delta\text{SNR} > 10\text{ dB}$) on held-out synthetic segments, a troubling disconnect persists when neural denoisers are inserted ahead of real downstream decoders [14]–[22]. Practitioners repeatedly encounter three unanswered questions:

1. *Does better waveform reconstruction guarantee better task decoding?* Different EEG paradigms encode information in fundamentally distinct physical substrates: spatial $\mu/\beta$ event-related desynchronization/synchronization (ERD/ERS) covariance in motor imagery (MI) [23], slow-wave $\delta$ ($0.5\text{–}4\text{ Hz}$) and spindle ($12\text{–}16\text{ Hz}$) morphology in sleep staging [24], multi-second broadband spectral envelopes in affective computing [25], and narrowband phase-locked harmonics ($f_0, 2f_0, 3f_0, 4f_0$) in steady-state visual evoked potentials (SSVEP) [30], [31]. A single-channel MSE-trained network that smooths high-frequency transients or suppresses slow-wave baselines can simultaneously improve broadband RRMSE while erasing task-defining neural features.
2. *How do deployment protocols and realism stressors alter rankings?* Most studies test only single-artifact, oracle-checkpoint plug-and-play inference on clean-trained classifiers (**P1**), ignoring whether test-time denoising adds value over a noise-augmented classifier (**P2**), whether co-training the decoder with the denoiser (**P3**) compensates for spectral drift, what damage the denoiser inflicts on artifact-free segments (*clean preservation*), and how oracle single-artifact checkpoints behave under realistic composite `EOG+EMG` contamination or artifact-type mismatch.
3. *Can explainable signal-level proxies replace multi-task downstream evaluation?* Concurrent work *TriX-EEG* [13] recently proposed complementing signal validity (`DS`) with removal faithfulness (`FS`, decomposing artifact gain error `AGE` and conditional neural leakage `CNL`) and gradient/intervention-based explanation reliability (`RS`, including Band Artifact Consistency `BAC`), aggregating them into a single Trustworthy Denoising Score (`TDS`). However, whether reference- or perturbation-based proxies remain rank-consistent with downstream decoding outside single-channel MI—and whether black-box spectral deletion metrics are mathematically sound—has never been tested across heterogeneous physiological regimes.

To resolve these questions from first principles, we build and release **MTB-EEG** (*Multi-Task Downstream Evaluation Benchmark for EEG Denoising Models*). MTB-EEG standardizes a leakage-safe, four-layer evaluation engine across **four tasks, seven public cohorts, nine canonical decoders, three deployment protocols (P1/P2/P3), clean-preservation safety controls, composite/mismatch stress tests, and hardware efficiency profiling**, encompassing **1,168,508** paired baseline cells and 985 cross-subject/cross-dataset mechanistic, proxy-audit, and factorial shards.

Triggered by two counterintuitive anomalies in our v1.0 benchmark—universal negative plug-and-play gains on SSVEP ($-3.06$ to $-29.46\text{ pp}$) and catastrophic slow-wave collapse on generic sleep staging ($-8.40$ to $-24.48\text{ pp}$)—we perform a first-principles physical audit drawing upon multi-channel rectified flow (*DenoFlow* [11]) and single-channel 6-band adaptive routing (*BandRouteNet* [12], [13]). Our main contributions are fivefold:

1. **Leakage-Safe Four-Layer Multi-Task Benchmark**: We establish MTB-EEG across MI (BCIC-IV-2a, OpenBMI), Sleep Staging (Sleep-EDF-78, MASS-SS3), Emotion Recognition (DEAP), and SSVEP (Tsinghua Benchmark-40, BETA-40), enforcing disjoint train/test artifact pools, SHA-256 input parity, same-domain signal auditing, and independent-unit paired inference (5,000$\times$ cluster bootstrap 95% confidence intervals and Holm–Bonferroni Wilcoxon $q$-values without pseudoreplication).
2. **Protocol Disentanglement & Realism Stress Discovery**: Across 16 v1.0 baselines, we demonstrate sharp cross-task rank inversions between Emotion/MI and Sleep/SSVEP, quantify when **P2** noise augmentation renders **P1** denoising redundant, show that lightweight residual blending ($\alpha \in \{0.2, 0.5\}$) rescues generic sleep collapse ($-31.05\text{ pp} \to -0.53\text{ pp}$ clean distortion), and reveal that blind classical/spatial methods (`ASR`, `BandpassNotch`) outperform all oracle single-artifact neural models under composite `EOG+EMG` and prior-mismatch stress.
3. **Cross-Task Audit of Removal Faithfulness & `BAC` Sign-Flip Theorem**: Evaluating *TriX-EEG* metrics across all 74 multi-task audit units, we replicate `FS`'s validity in single-artifact MI ($\rho=+0.768/+0.861$) but expose its collapse in Sleep ($\rho=+0.167/+0.024$) and SSVEP ($\rho=+0.274/+0.449$) due to `AGE`–`CNL` cancellation. We prove mathematically (Proposition 1) that *TriX-EEG*'s Eq. (31) black-box `BAC` suffers a sign-flip pathology by perturbing reconstructed output $f_\theta(\mathbf{y})$ instead of removed artifact $\hat{\mathbf{a}}(\mathbf{y})=\mathbf{y}-f_\theta(\mathbf{y})$—scoring an ideal 4 Hz high-pass EOG remover $3.6\times$ below `Identity` ($0.124$ vs. $0.449$) and inverting DEAP rank correlation ($\rho=-0.500 \to +0.976$ once corrected)—and propose complex-spectral **Task-Band $\text{CNL}_b$**, which restores Sleep/SSVEP correlation to $\rho=+0.926\text{–}+0.976$.
4. **First-Principles SSVEP Cure**: We identify four physical causes of SSVEP denoising failure (out-of-band SNR dilution where nominal $0\text{ dB}$ EOG yields $+22.94\text{ dB}$ in-band $[8\text{–}80\text{ Hz}]$ SNR; 1D $1/f$ MSE erasing $2f_0\text{–}4f_0$ harmonics to $37\%$; analytic per-trial $\mathbf{S}_{xx}^{-1}$ whitening in `FBCCA` vs. frozen spatial weights in deep decoders; and channel-independent covariance breakage). Designing a label-free multi-channel blind rectified-flow denoiser with trial-global RMS normalization and frequency-balanced complex-spectral loss (`DenoFlow-MC+ComplexSpec`) recovers $+17.84/+13.16\text{ pp}$ on unseen Benchmark-40 and $+7.55/+14.25\text{ pp}$ on unseen BETA-40 across 4 SNRs ($+14.27/+9.85\text{ pp}$ and $+5.55/+11.12\text{ pp}$ at Core-3-SNR) with $\ge 97\%$ harmonic retention.
5. **Cross-Paradigm Showdown, $2\times 2$ Factorial Disentanglement, & Regime-Specialization Law**: Comparing `BandRouteNet` and `DenoFlow-MC` under identical zero-target-subject-leakage blind training across all four tasks—augmented by a controlled $2\times 2$ factorial ablation (`BandRouteNet+ComplexSpec`)—proves that multi-channel spatial geometry (not spectral loss alone) drives SSVEP and MI gains while achieving $6.3\text{–}18.5\times$ lower multi-channel latency via $\mathcal{O}(1)$ Stage-1 spatial collapse, whereas 1D 6-band routing excels on single-channel Sleep ($+2.83/+8.37\text{ pp}$ cross-montage without manual $\alpha$) and 4 s broadband DEAP emotion decoding ($+8.50\text{ pp}$, composite $+10.24\text{ pp}$).

---

## II. Related Work

### A. Classical, Spatial, and Deep EEG Artifact Removal
Classical EEG preprocessing relies on zero-phase bandpass/notch filtering, wavelet thresholding [32], blind source separation via Independent Component Analysis with automated component classification (`ICA-ICLabel`) [33], and Riemannian/PCA subspace rejection via Artifact Subspace Reconstruction (`ASR`) [34], [35]. While calibration-light and blind to artifact identity, linear spatial filters require multi-channel montages and struggle when myogenic spectra overlap broadband cortical activity.

Following EEGDenoiseNet [4], supervised neural denoisers framed artifact removal as single-channel 1D waveform regression $\hat{\mathbf{x}} = f_\theta(\mathbf{y})$, spanning CNN/ResNet backbones (`SimpleCNN`, `FCNN`, `ResCNN`) [4], self-attention and transformer hybrids (`EEGDnet` [5], `CT-DCENet` [7], `GCTNet` [8]), interactive frequency–time networks (`EEGIFNet` [6]), dual-branch/complex convolutions (`DuoCL` [9], `ComplexCNN`), state-space/recurrent hybrids (`EEGDiR` [10]), and adaptive 6-band FFT routing (`BandRouteNet` / `BRAANetV2` [12]). Nearly all of these architectures process each electrode independently (`[B,C,T] -> [B*C,1,T]`) under per-channel standardization and time-domain $L_1/L_2$ objectives, requiring separate oracle checkpoints for EOG versus EMG. Recently, He *et al.* [11] introduced *DenoFlow* for within-subject SSVEP denoising, coupling multi-channel spatial–temporal rectified flow [36] with an auxiliary supervised task-classifier loss. MTB-EEG generalizes rectified-flow denoising into a strictly *label-free, zero-subject-leakage* cross-dataset/cross-task paradigm via frequency-balanced complex-spectral supervision and benchmarks it directly against `BandRouteNet` and 16 classical/neural baselines.

### B. EEG Denoising Benchmarks and Explainable Evaluation
Existing evaluations suffer from three structural blind spots: (i) signal-only benchmarks [4] report waveform RRMSE, CC, and $\Delta\text{SNR}$ on 2 s single-channel crops without downstream decoders; (ii) task-coupled studies typically test a single paradigm (within-dataset SSVEP [11] or single-channel C3/C4 MI [13]) under clean-trained classifiers (**P1**), omitting noise-augmented (**P2**) and co-trained (**P3**) baselines, clean-input distortion controls, and multi-artifact mismatch stressors; and (iii) *TriX-EEG* [13] recently decomposed artifact removal into Signal Validity (`DS`), Removal Faithfulness (`FS`), and Explanation Reliability (`RS`), condensed into a geometric-mean scalar (`TDS`). Auditing *TriX-EEG* across four physiologically distinct tasks and three deployment protocols delineates exactly where faithfulness and attribution proxies succeed, where they fail, and why stratified multi-task downstream evaluation cannot be collapsed into any single scalar score.

---

## III. The MTB-EEG Benchmark and Four-Layer Protocol

### Table I: Unified Scope of the MTB-EEG Multi-Task Downstream Benchmark

| Task Regime | Datasets | Evaluation Paradigms | Ch / Rate / Win | Downstream Decoders | Primary Metric | Key Spectral Substrate | Indep. Units $N$ |
|---|---|---|---|---|---|---|---:|
| **Motor Imagery (MI)** | BCIC-IV-2a [26] | Cross-session ($\text{S1}\to\text{S2}$), Zero-cal LOSO | 22 ch / 256 Hz / 4.0 s | `EEGNetRef` [15], `IFNet` [16] | Balanced Acc. (4-class) | Spatial $\mu$ (8–12 Hz) & $\beta$ (13–30 Hz) ERD/ERS | $9 + 9$ |
| | OpenBMI MI [27] | Cross-session ($N=54$), Zero-cal 5-fold ($N=5$) | 20 ch / 256 Hz / 4.0 s | `EEGNetRef`, `IFNet` | Balanced Acc. (2-class) | Sensorimotor $\mu/\beta$ spatial covariance | $54 + 5^\dagger$ |
| **Sleep Staging** | Sleep-EDF-78 [28] | Subject-wise 10-fold, Cross-night ($\text{N1}\leftrightarrow\text{N2}$) | 1 ch / 100 Hz / 30.0 s | `AttnSleep` [18], `DeepSleepNet` [17] | Macro-F1 (5-stage) | Slow-wave $\delta$ (0.5–4 Hz), $\theta$, spindles (12–16 Hz) | $10 + 75$ |
| | MASS-SS3 [29] | Subject-wise ($N=31$ folds / 5-fold cross-DS) | 1 ch / 100 Hz / 30.0 s | `AttnSleep`, `DeepSleepNet` | Macro-F1 (5-stage) | Slow-wave $\delta$ K-complexes & sleep spindles | $31$ ($5^\dagger$) |
| **Emotion Recognition** | DEAP [25] | 5-fold Trial CV ($\times 3$ seeds) & 5-fold Cross-Subj | 28 ch / 128 Hz / 60 s ($15\times 4$ s) | `TSception` [19], `DeepConvNet` [20] | Macro-F1 (Valence, Arousal) | Broadband fronto-temporal asymmetry (4–45 Hz) | $20$ |
| **SSVEP** | Benchmark-40 [30] | Cross-block + Cross-dataset ($\text{BETA}\to\text{Bench}$) | 9 ch / 256 Hz / 1.0 s | `FBCCA` [21], `CNNFormer`, `SSVEPformer` [22] | Balanced Acc. (40-class) | Phase-locked narrowband harmonics ($f_0\dots 4f_0$, 8–80 Hz) | $35$ |
| | BETA-40 [31] | Cross-block + Cross-dataset ($\text{Bench}\to\text{BETA}$) | 9 ch / 256 Hz / 1.0 s | `FBCCA`, `CNNFormer`, `SSVEPformer` | Balanced Acc. (40-class) | Low-SNR real-world occipital harmonics (8–80 Hz) | $70$ |

*$^\dagger$Strata with $N=5$ folds have a discrete two-sided paired Wilcoxon floor of $p_{\min}=2/2^5 = 0.0625$ and are reported with 5,000$\times$ cluster bootstrap 95% CIs without claiming $q<0.05$.*

### A. Physiological Task Regimes and Leakage-Safe Partitioning
- **Contamination Model and Strict Train/Test Artifact Separation**: Physiological artifact sources (`EOG`, `EMG`, `ECG`, `motion`) from EEGDenoiseNet [4] and PhysioNet motion recordings [3] are partitioned deterministically via fixed hash seeds into disjoint `train` (80%) and `test` (20%) pools prior to any experiment. Multi-channel projection uses physiologically structured lead-field matrices $\mathbf{M}_a \in \mathbb{R}^{C \times K_a}$, calibrated across an 11-point nominal SNR grid $\{-7, -6, \dots, +2, +5\}\text{ dB}$ (with $\{-5, 0, +5\}\text{ dB}$ as Core-3-SNR), verified via SHA-256 digests.
- **Zero Pseudoreplication**: All statistical inference aggregates strictly to independent physical units $u \in \{1,\dots,N\}$ before computing 5,000$\times$ paired cluster bootstrap 95% CIs and two-sided Wilcoxon signed-rank $p$-values with Holm–Bonferroni correction ($q_{\text{Holm}}$).

### B. Four-Layer Measurement Architecture
Let $\mathbf{x} \in \mathbb{R}^{C \times T}$ denote clean EEG, $\mathbf{a}$ the injected artifact, $\mathbf{y} = \mathbf{x} + \mathbf{a}$ the contaminated input, $\hat{\mathbf{x}} = f_\theta(\mathbf{y})$ the denoised output, and $\hat{\mathbf{a}} = \mathbf{y} - \hat{\mathbf{x}}$ the estimated removed artifact.

1. **Layer 1 — Same-Domain Signal Quality & Removal Faithfulness**: Evaluated strictly in each decoder's native sampling rate ($100$, $128$, or $256\text{ Hz}$). Projecting $\hat{\mathbf{a}} = \alpha \mathbf{a} + \beta \mathbf{x} + \mathbf{r}$ yields:

$$\text{AGE} = |\alpha - 1|, \qquad \text{CNL} = |\beta| \frac{\|\mathbf{x}\|_2}{\|\mathbf{a}\|_2 + \varepsilon}, \qquad L_{\text{clean}} = \frac{\|\mathbf{x} - f_\theta(\mathbf{x})\|_2}{\|\mathbf{x}\|_2 + \varepsilon}. \tag{1}$$

To overcome $1/f$ low-frequency domination in broadband `CNL`, we introduce **Task-Band Complex-Spectral Conditional Neural Leakage ($\text{CNL}_b$)** by projecting band-restricted complex FFT coefficients $\mathcal{F}_b(\hat{\mathbf{a}})$ onto $\{\mathcal{F}_b(\mathbf{a}), \mathcal{F}_b(\mathbf{x})\}$ in $\mathbb{C}^{M_b}$:

$$\text{CNL}_b = |\beta_b| \frac{\|\mathcal{F}_b(\mathbf{x})\|_2}{\|\mathcal{F}_b(\mathbf{a})\|_2 + \varepsilon}. \tag{2}$$

2. **Layer 2 — Three Deployment Protocols**: **P1 (`frozen_clean`)** plug-and-play on clean-trained decoders; **P2 (`noise_augmented`)** test-time denoising ahead of noise-augmented decoders; **P3 (`denoiser_aware`)** decoders co-trained on denoised training mixtures.
3. **Layer 3 — Downstream Utility & Safety Estimands**:

$$\Delta_{\text{loss},u} = s_u^{\text{clean}} - s_u^{\text{noisy}}, \quad \Delta_{\text{plugin},u} = s_u^{\text{sys}} - s_u^{\text{noisy}}, \quad \Delta_{\text{clean},u} = s_u^{\text{pres}} - s_u^{\text{clean}}, \quad H = \frac{1}{N}\sum_{u=1}^N \mathbb{I}(\Delta_{\text{plugin},u} < 0). \tag{3}$$

4. **Layer 4 — Realism Stress Tests & Efficiency**: Evaluates blind **Composite `EOG+EMG`**, **Oracle Prior Mismatch** (`trueEMG/ckptEOG`, `trueEOG/ckptEMG`), and **Sequential Cascade** (`ckptEOG_then_EMG`), alongside parameter count, per-trial latency (ms), real-time factor ($\text{RTF}$), and peak GPU memory.

---

## IV. First-Principles Mechanistic Diagnosis and Regime-Specialized Baselines

### A. Physical Anatomy of Cross-Task Denoising Failure
1. **Broadband vs. Passband SNR Dilution in SSVEP**: Nominal $0\text{ dB}$ broadband $[1\text{–}45\text{ Hz}]$ mixtures yield $+22.94\text{ dB}$ (EOG) and $+9.20\text{ dB}$ (motion) true in-band $[8\text{–}80\text{ Hz}]$ SNR vs. $+1.12\text{ dB}$ (EMG) and $+1.35\text{ dB}$ (ECG). Recalibrating SNR strictly within $[8\text{–}80\text{ Hz}]$ flips spatial `ASR` strongly positive ($+10.11\text{ pp}$ on `CNNFormer`, $+8.97\text{ pp}$ on `SSVEPformer` in Benchmark-40).
2. **$1/f$ Spectral Bias and Harmonic / Slow-Wave Erasure**: Unweighted 1D MSE attenuates clean SSVEP harmonics in `EEGDnet` monotonically from $0.91$ ($f_0$) to $0.72$ ($2f_0$), $0.50$ ($3f_0$), and $0.37$ ($4f_0$), while EOG checkpoints strip $0.5\text{–}4\text{ Hz}$ N3 sleep slow waves.
3. **Analytic Per-Trial Spatial Whitening vs. Frozen Spatial Filters**: `FBCCA`'s per-trial $\mathbf{S}_{xx}^{-1}$ analytically nulls low-rank ($K_a < C$) spatial artifacts, losing only $3.3\text{–}4.5\text{ pp}$ in-band whereas fixed-weight deep decoders lose $15.3\text{–}23.9\text{ pp}$; conversely, 1D channel-independent neural denoising breaks $\mathbf{S}_{xx}^{-1}$ conditioning.
4. **Cross-Task Domain Adaptation Asymmetry**: Resolved in Phases 3–5 via strictly zero-target-subject-leakage cross-subject/cross-dataset blind training across all four tasks.

### B. Multi-Channel Blind Rectified Flow (`DenoFlow-MC+ComplexSpec`)
Scaling each multi-channel window $\mathbf{Y} \in \mathbb{R}^{C \times W}$ by a single **trial-global RMS** scalar $s = \sqrt{\frac{1}{CW}\sum_{c,t} Y_{c,t}^2 + \varepsilon}$ preserves inter-electrode topography. Along $\mathbf{X}_\tau = (1-\tau)\mathbf{X}_0 + \tau \mathbf{X}_1$, `MultiChannelFieldNet` (per-channel stem, Stage-1 spatial-collapse convolution across $C$ electrodes, GroupNorm, sinusoidal $\tau$-conditioning, 4-layer Transformer bottleneck, full-resolution skip, and zero-initialized velocity head) is trained with:

$$\mathcal{L}_{\text{DF}} = \|v_\theta(\mathbf{X}_\tau, \tau) - (\mathbf{X}_1 - \mathbf{X}_0)\|_2^2 + \|\hat{\mathbf{X}}_1 - \mathbf{X}_1\|_2^2 + \lambda_{\text{spec}}\, \mathcal{L}_{\text{ComplexSpec}}(\hat{\mathbf{X}}_1, \mathbf{X}_1), \tag{4}$$

$$\mathcal{L}_{\text{ComplexSpec}}(\hat{\mathbf{X}}_1, \mathbf{X}_1) = \frac{1}{|\mathcal{B}|}\sum_{b \in \mathcal{B}} \frac{\mathbb{E}_{f \in b}\!\left[|\mathcal{F}_f(\hat{\mathbf{X}}_1) - \mathcal{F}_f(\mathbf{X}_1)|^2\right]}{\max\!\left(\mathbb{E}_{f \in b}[|\mathcal{F}_f(\mathbf{X}_1)|^2],\, \eta_0 \bar{E}_{\text{tot}}\right) + \varepsilon} + \lambda_{\text{oob}} \frac{\mathbb{E}_{f \notin \mathcal{B}}\!\left[|\mathcal{F}_f(\hat{\mathbf{X}}_1) - \mathcal{F}_f(\mathbf{X}_1)|^2\right]}{\bar{E}_{\text{tot}} + \varepsilon}. \tag{5}$$

### C. Single-Channel Adaptive 6-Band Routing (`BandRouteNet`) and $2\times 2$ Factorial Design
We port official `BandRouteNet` (`BRAANetV2`, $205{,}123$ parameters) [12], [13] and evaluate `BandRouteNet_EEGDN_Oracle` (zero-shot), `BandRouteNet_TaskBlind` (task-blind time/band MSE), and `BandRouteNet_TaskBlind_ComplexSpec` (augmented with Eq. 5 and single-channel dead-electrode guarding $\text{std}(\mathbf{x})/\text{std}(\mathbf{y}) \ge 10^{-3}$), completing the orthogonal $2\times 2$ factorial matrix ($\{\text{1D}, \text{Multi-Ch}\} \times \{\text{MSE}, \text{+ComplexSpec}\}$).

---

## V. Theoretical and Empirical Audit of Removal-Faithfulness and Attribution Proxies

> **Proposition 1 (Sign-Flip Pathology in Output-Perturbed Black-Box `BAC`)**:  
> Under *TriX-EEG*'s Eq. (31), $I_b^{\text{out}}(f_\theta) = \|f_\theta(\mathbf{y}) - f_\theta(\mathbf{y}_{-b})\|_2 / (\|f_\theta(\mathbf{y})\|_2 + \varepsilon)$, the trivial `Identity` mapping $f_{\text{id}}(\mathbf{y})=\mathbf{y}$ achieves high $\text{BAC}_{\text{Eq.31}}$ whenever artifact energy in $b^*$ is non-negligible, whereas an ideal spectral artifact remover $f^*(\mathbf{y}) = (\mathbf{I} - P_{b^*})\mathbf{y}$ satisfies $f^*(\mathbf{y}) - f^*(\mathbf{y}_{-b^*}) = \mathbf{0}$, forcing $I_{b^*}^{\text{out}}(f^*) = 0$ and $\text{BAC}_{\text{Eq.31}}(f^*) = 1 - q_{b^*} \to 0 < \text{BAC}_{\text{Eq.31}}(f_{\text{id}})$. Defining sensitivity on the **removed artifact** $\hat{\mathbf{a}}_\theta(\mathbf{y}) = \mathbf{y} - f_\theta(\mathbf{y})$ via $I_b^{\text{rem}}(f_\theta) = \|\hat{\mathbf{a}}_\theta(\mathbf{y}) - \hat{\mathbf{a}}_\theta(\mathbf{y}_{-b})\|_2 / (\|\hat{\mathbf{a}}_\theta(\mathbf{y})\|_2 + \varepsilon)$ (with $\sum_{b'} I_{b'}^{\text{rem}} = 0 \implies \text{BAC}_{\text{corr}} := 0$) strictly restores $\text{BAC}_{\text{corr}}(f_{\text{id}}) = 0$ and $\text{BAC}_{\text{corr}}(f^*) = q_{b^*} \to 1$.

### Table II: Cross-Task Spearman Rank Correlation ($\rho$) Between Proxies and Downstream Gain

| Downstream Scenario | Models $N$ | CC | $\Delta$SNR | TriX DS (L1) | TriX FS (L2) | $U_{\text{CNL}}$ (Broad) | Task-Band CNL | Clean Identity | BAC (Corr.) | BAC (Eq.31) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MI_EOG_P1` (*TriX Repl.*) | 15 | $+0.700^*$ | $+0.643^*$ | $+0.714^*$ | **$+0.768^*$** | $+0.604^*$ | $+0.446$ | $+0.514^*$ | $+0.654^*$ | $+0.109$ |
| `MI_EMG_P1` | 15 | $+0.807^*$ | $+0.757^*$ | $+0.768^*$ | **$+0.861^*$** | $+0.704^*$ | $+0.721^*$ | $+0.711^*$ | $+0.582$ | $+0.354$ |
| `MI_All4_P1` (`frozen_clean`) | 15 | **$+0.814^*$** | $+0.782^*$ | $+0.807^*$ | $+0.739^*$ | $+0.518^*$ | $+0.561^*$ | $+0.554^*$ | $+0.527$ | $+0.227$ |
| `MI_All4_P2` (`noise_aug`) | 15 | $+0.975^*$ | **$+0.989^*$** | $+0.982^*$ | $+0.786^*$ | $+0.857^*$ | $+0.886^*$ | $+0.879^*$ | $+0.545$ | $+0.609^*$ |
| `MI_All4_P3` (`denoiser_aware`) | 5 | $+0.800$ | $+0.800$ | **$+0.900^*$** | $+0.800$ | **$+0.900^*$** | **$+0.900^*$** | $+0.500$ | $+0.600$ | $+0.800$ |
| `MI_Composite_P1` (`EOG+EMG`) | 14 | **$+0.732^*$** | $+0.714^*$ | $+0.666^*$ | $+0.728^*$ | $+0.226$ | $-0.288$ | — | — | — |
| `Emotion_DEAP_P1` | 8 | $+0.929^*$ | $+0.929^*$ | **$+1.000^*$** | $+0.976^*$ | $+0.476$ | $+0.595$ | $+0.786^*$ | $+0.976^*$ | $-0.500$ |
| `Emotion_DEAP_P2` | 8 | $+0.952^*$ | $+0.905^*$ | **$+0.976^*$** | $+0.952^*$ | $+0.548$ | $+0.619$ | $+0.833^*$ | $+0.952^*$ | $-0.476$ |
| `Emotion_DEAP_P3` | 6 | $+0.714$ | $+0.943^*$ | $+0.943^*$ | **$+1.000^*$** | $+0.714$ | $+0.886^*$ | $+0.886^*$ | **$+1.000^*$** | $-0.371$ |
| `Emotion_Composite_P1` | 13 | $+0.401$ | $+0.467$ | $+0.494$ | $+0.418$ | $+0.566^*$ | **$+0.632^*$** | — | — | — |
| `Sleep_MASS_P1` (`generic`) | 8 | $+0.952^*$ | $+0.952^*$ | **$+0.976^*$** | **`+0.167`** | $+0.905^*$ | $+0.929^*$ | $+0.881^*$ | **`-0.524`** | $+0.881^*$ |
| `Sleep_EDF_P1` (`generic`) | 8 | $+0.952^*$ | $+0.952^*$ | **$+0.976^*$** | **`+0.024`** | **$+0.976^*$** | **$+0.976^*$** | $+0.857^*$ | **`-0.619`** | $+0.905^*$ |
| `SSVEP_FBCCA_P1` | 18 | $+0.620^*$ | $+0.616^*$ | $+0.589^*$ | **`+0.274`** | $+0.794^*$ | **$+0.938^*$** | $+0.816^*$ | $-0.140$ | $-0.287$ |
| `SSVEP_Deep_P1` | 18 | $+0.688^*$ | $+0.674^*$ | $+0.663^*$ | **`+0.449`** | $+0.754^*$ | **$+0.926^*$** | $+0.773^*$ | $+0.280$ | $-0.482^*$ |

---

## VI. Comprehensive Experimental Results

### A. v1.0 Cross-Task Baseline Matrix and Protocol Disentanglement

| Task Regime (Primary Metric) | Interface / Stratum | Clean (%) | Noisy P1 (%) | Best Neural P1 ($\Delta_{\text{plugin}}$, $\Delta_{\text{clean}}$) | Best Classical/Spatial P1 | P2 Noisy (`Id.`) | Best P2 System | Best P3 Co-Trained |
|---|---|---:|---:|---|---|---:|---|---|
| **Emotion** (DEAP, Macro-F1, $N=20$) | `final12` (4 strata) | 57.80 | 46.62 | **`ResCNN`: 53.98% (+7.35 pp, -0.21 pp)** | `BandpassNotch`: 51.38% (+4.76 pp) | 49.11% | `ResCNN`: 52.47% | `ResCNN`: 52.34% |
| **Motor Imagery** (Bal. Acc, $N=9,54$) | `native` (8 strata) | 61.16 | 46.75 | **`EEGDnet`: 52.12% (+5.36 pp, -2.86 pp)** | `ASR`: 50.68% (+3.93 pp, -0.18 pp) | 52.41% | **`ASR`: 53.83%** | **`EEGDnet`: 54.49%** |
| **Sleep Staging** (Macro-F1, $N=10,31,75$) | `generic` (6 strata) | 67.59 | 40.70 | `EEGDnet`: 32.31% (-8.40 pp, -31.05 pp) | **`BandpassNotch`: 42.38% (+1.68 pp)** | 55.12% | `Identity`: 55.12% | **`EEGDnet`: 55.52%** |
| **Sleep Staging** (Residual Interface) | $\alpha \in \{0.2, 0.5\}$ | 67.59 | 40.70 | **`ResCNN`: 47.54% (+4.27 pp, -0.53 pp)** | `BandpassNotch`: 42.38% (+1.68 pp) | 55.12% | `Bandpass`: 55.28% | — |
| **SSVEP** (40-class Bal. Acc, $N=35,70$) | Broadband [1–45 Hz] | 62.19 | 57.04 | `EEGDnet`: 49.79% (-7.26 pp, -9.84 pp) | **`BandpassNotch`: 57.09% (+0.05 pp)** | 54.88% | `Bandpass`: 54.92% | `SimpleCNN`: 51.40% |

### B. Realism Stress Tests and Layer-4 Efficiency Profile

| Method | Mode | Composite `EOG+EMG` | True EMG / Ckpt EOG | True EOG / Ckpt EMG |
|---|---|---:|---:|---:|
| `ASR` | Blind Spatial | **+2.47 pp** | +2.58 pp | **+4.16 pp** |
| `BandpassNotch` | Blind Spectral | +1.59 pp | **+2.68 pp** | +1.81 pp |
| `Identity` | Reference | +0.00 pp | +0.00 pp | +0.00 pp |
| `WaveletBayes` | Blind 1D | -3.57 pp | -2.34 pp | -5.33 pp |
| `EEGDnet` (`EOG` / `EMG`) | Oracle 1D | -4.04 / -7.82 pp | -7.79 / -9.06 pp | -3.44 / -11.09 pp |
| `EEGDnet` (`EOG_then_EMG`) | Cascade 1D | -9.61 pp | — | — |
| `ResCNN` (`EOG` / `EMG` / Chain) | Oracle 1D | -11.09 / -9.05 / -16.75 pp | -14.96 / -9.85 pp | -8.07 / -12.51 pp |
| `CT-DCENet` (`EOG` / `EMG` / Chain) | Oracle 1D | -11.05 / -17.73 / -21.82 pp | -14.07 / -18.76 pp | -11.33 / -22.83 pp |

### C. First-Principles SSVEP Ablation Ladder and Harmonic Cure (4-SNR Grid $\{-7, -5, 0, +5\}\text{ dB}$)
- **`V1_SingleCh_PB_MSE` (1D SSVEP-Adapted)**: $+2.17/+2.67\text{ pp}$ on Benchmark-40 (`CNNFormer`/`SSVEPformer`) and $+4.15/+5.32\text{ pp}$ on BETA-40, but $-10.14/-3.50\text{ pp}$ clean distortion and $-7.18\text{ pp}$ `FBCCA` harm ($4f_0$ retention $55\%$).
- **`V2_DenoFlow_MC_Flow` (9-ch Flow MSE)**: Leaps to $+18.03/+12.79\text{ pp}$ on Benchmark-40 ($+14.56/+9.54\text{ pp}$ at Core-3-SNR) and $+7.83/+13.97\text{ pp}$ on BETA-40, slashing clean distortion $18\times$ ($-10.14 \to -0.57\text{ pp}$).
- **`V3_DenoFlow_MC_ComplexSpec` (0 Class Labels)**: $+17.84/+13.16\text{ pp}$ on Benchmark-40 ($\Delta_{\text{clean}}=-0.50/-0.14\text{ pp}$, composite $+8.12/+3.98\text{ pp}$, $97.4\text{–}98.0\%$ harmonic retention) and $+7.55/+14.25\text{ pp}$ on BETA-40—matching $96\text{–}97\%$ of supervised `V4` ($+18.55/+13.67\text{ pp}$) and beating per-subject `WithinSubj_DenoFlow` ($+16.06/+11.84\text{ pp}$).

### D. Cross-Paradigm Showdown (`BandRouteNet` vs. `DenoFlow-MC`) & $2\times 2$ Factorial Disentanglement (Strict Core-3-SNR $\{-5, 0, +5\}\text{ dB}$)

#### Table V: Zero-Target-Subject-Leakage Cross-Paradigm Showdown Across All 4 Tasks (Core-3-SNR)

| Task & Cross-Split ($N$) | Decoders | Method | Spatial / Params | P1 Gain (pp) | P2 Gain (pp) | Comp. `EOG+EMG` (pp) | $\Delta_{\text{clean}}$ (pp) | DS / FS | CNL $\downarrow$ | $L_{\text{clean}} \downarrow$ | Lat. (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SSVEP** `beta->bench` ($N=35$, In-Band) | `CNNFormer` / `SSVEPformer` | `BandRouteNet_EEGDN` | 1D / 0.21M | -1.46 / -1.60 | -2.64 | — | -2.29 / -0.36 | 0.481 / 0.600 | 0.249 | 0.191 | 46.0 |
| | | `BandRouteNet_TaskBlind` | 1D / 0.21M | +0.36 / +1.05 | -0.79 | -0.76 / +0.24 | -8.86 / -2.64 | 0.484 / 0.576 | 0.323 | 0.324 | 46.0 |
| | | `BandRouteNet_TaskBlind+CSpec` | 1D / 0.21M | `-4.93 / -0.54` | `-5.99` | `-7.02 / -2.07` | `-15.57 / -4.64` | `0.442 / 0.568` | `0.435` | `0.415` | 46.0 |
| | | **`DenoFlow_MC_ComplexSpec`** | **9-ch / 2.74M** | **`+14.27* / +9.85*`** | **`+11.23`** | **`+8.12 / +3.98`** | **`-0.50 / -0.14`** | **0.749 / 0.821** | **0.104** | **0.091** | **2.5** |
| **SSVEP** `bench->beta` ($N=70$, In-Band) | `CNNFormer` / `SSVEPformer` | `BandRouteNet_TaskBlind` | 1D / 0.21M | +1.57 / +3.65 | +1.77 | -1.17 / +5.16 | -3.29 / -0.39 | 0.522 / 0.559 | 0.209 | 0.165 | 30.3 |
| | | `BandRouteNet_TaskBlind+CSpec` | 1D / 0.21M | `-0.91 / +3.00` | `-0.31` | `-3.99 / +4.52` | `-5.79 / -0.57` | `0.503 / 0.568` | `0.298` | `0.251` | 30.3 |
| | | **`DenoFlow_MC_ComplexSpec`** | **9-ch / 2.74M** | **`+5.55* / +11.12*`** | **`+4.80`** | **`+1.11 / +8.39`** | **`-1.00 / -0.25`** | — | — | — | **2.5** |
| **MI** `BCIC-IV-2a` LOSO ($N=9$) | `EEGNetRef` / `IFNet` | `BandRouteNet_EEGDN` | 1D / 0.21M | +7.26 / +2.49 | +2.04 / +4.00 | +3.80 / +3.20 | -5.36 / -0.42 | 0.577 / 0.639 | 0.269 | 0.483 | 80.7 |
| | | `BandRouteNet_TaskBlind` | 1D / 0.21M | +8.25 / +3.63 | +3.12 / +4.57 | +8.72 / +7.51 | **-0.27 / -1.00** | 0.607 / 0.634 | 0.155 | **0.178** | 80.7 |
| | | `BandRouteNet_TaskBlind+CSpec` | 1D / 0.21M | `+8.11 / +2.89` | `+2.92 / +4.10` | `+8.49 / +6.43` | `-1.08 / -2.43` | `0.600 / 0.631` | `0.176` | `0.186` | 80.7 |
| | | **`DenoFlow_MC_ComplexSpec`** | **22-ch / 2.81M** | **`+10.81* / +7.34*`** | **`+4.29 / +8.06`** | **`+13.88* / +12.23*`** | -0.85 / -1.58 | **0.707 / 0.745** | **0.090** | 0.192 | **12.8** |
| **Sleep** `EDF->MASS` ($N=5^\dagger$ folds) | `AttnSleep` / `DeepSleepNet` | `BandRouteNet_EEGDN` | 1D / 0.21M | -0.11 / -2.80 | -13.07 / -17.55 | — | -35.95 / -60.93 | 0.445 / 0.605 | 0.500 | 0.787 | 22.2 |
| | | `DenoFlow_1D_ComplexSpec` | 1D / 2.70M | +12.21 / +17.82 | -3.46 / -1.73 | -2.20 / +11.77 | -3.19 / -4.50 | 0.492 / 0.573 | 0.278 | **0.320** | **8.5** |
| | | `BandRouteNet_TaskBlind+CSpec` | 1D / 0.21M | `+9.85 / +18.07` | `-5.77 / -1.82` | `-7.95 / +8.05` | `-4.41 / -4.74` | `0.489 / 0.577` | `0.297` | `0.349` | 22.2 |
| | | **`BandRouteNet_TaskBlind`** | **1D / 0.21M** | **`+13.97 / +20.13`** | **`-1.01 / +1.74`** | **`+3.00 / +11.97`** | **`-2.05 / -2.75`** | **0.493 / 0.575** | **0.256** | 0.321 | 22.2 |
| **Sleep** `MASS->EDF78` ($N=5^\dagger$ folds) | `AttnSleep` / `DeepSleepNet` | `DenoFlow_1D_ComplexSpec` | 1D / 2.70M | -1.01 / -2.34 | -12.05 / -15.57 | -14.64 / -3.71 | -9.45 / -14.93 | — | — | — | **8.5** |
| | | **`BandRouteNet_TaskBlind`** | **1D / 0.21M** | **`+2.83 / +8.37`** | **`-7.06 / -6.31`** | -12.21 / **`+5.02`** | **`-5.29 / -7.57`** | **0.483 / 0.569** | **0.321** | **0.389** | 22.9 |
| **Emotion** `DEAP` 5-Fold ($N=20$) | All 4 Families (`TS` / `DC`) | `DenoFlow_MC_ComplexSpec` | 28-ch / 2.34M | +5.32 (+6.04/+4.60) | +3.31 | +5.69 | -2.02 | 0.724 / 0.814 | 0.116 | 0.126 | **56.7** |
| | | **`BandRouteNet_TaskBlind`** | **1D / 0.21M** | **`+8.50*` (+11.57/+5.44)** | **`+5.05`** | **`+10.24*`** | **`+0.26`** | **0.762 / 0.835** | **0.086** | **0.079** | 699.6 |

#### Table VI: Summary of $2\times 2$ Factorial Disentanglement (Mean Deep-Decoder P1 Gain in pp, Core-3-SNR)

| Spatial Geometry | Training Objective | SSVEP Bench (9-ch) | SSVEP BETA (9-ch) | MI LOSO (22-ch) |
|---|---|---:|---:|---:|
| 1D Channel-Indep. (`BandRouteNet`) | Time/Band MSE | `+0.71` | `+2.61` | `+5.94` |
| 1D Channel-Indep. (`BandRouteNet`) | $+$ComplexSpec (Eq. 5) | `-2.74` | `+1.05` | `+5.50` |
| Multi-Channel (`DenoFlow`) | Flow MSE Only (`V2`) | `+12.05` | `+8.40` | — |
| Multi-Channel (`DenoFlow`) | $+$ComplexSpec (`V3`) | **`+12.06`** | **`+8.34`** | **`+9.08`** |

### G. Deployment Robustness (`SafeGate`), Realism Suite v2, and Unified Any-Montage `SpatialBandFlow`

Across **198 zero-target-subject-leakage shards** (`leaderboard/phase6_robust_usable_v1.md`, **Fig. 9**), Phase 6 evaluates localized bursts (`Burst-25%`), single-electrode impedance pops (`BadCh-Pop`, `8×` RMS), ultra-short `0.5 s` SSVEP windows, continuous-stream expected utility $\mathbb{E}[\Delta_{\text{stream}}]$, and cross-hardware montage transfer:
1. **Model-Agnostic `SafeGateDenoiser`**: Strictly single-trial MAD bad-channel isolation + sub-window trust gating + zero-calibration *Neural-Theft Veto* rescues `BandRouteNet_EEGDN_Oracle` clean collapse by **`+29.75 pp`** on MASS-SS3 and **`+17.27 pp`** on Sleep-EDF-78 (`X_cal = None`), flips cross-montage `DenoFlow-1D` Core-3 gain on Sleep-EDF-78 from **`-3.08 pp` to `+5.07 pp`**, and boosts `DenoFlow-MC` `BadCh-Pop` recovery from `+2.90 → +43.64 pp` (`SSVEP Bench`), `+1.13 → +29.80 pp` (`SSVEP BETA`), and `+8.01 → +25.68 pp` (`MI`, all $p \le 3.9\times 10^{-3}$).
2. **Unified Any-Montage `SpatialBandFlow` (`0.56M` params)**: Combines 6-band FFT spectral routing, parallel dilated depthwise-separable TCNs, and permutation-equivariant `Any-C` Axial Self-Attention inside $K=4$ Rectified Flow—**simultaneously achieving #1 Core-3 and Composite gains on 22-ch MI (`+9.91 / +14.02 pp`; `+SafeGate` `BadCh-Pop +26.35 pp`) and 28-ch DEAP (`+8.96 / +10.64 pp` on P1, `+5.18 / +5.19 pp` on P2, at `2.7×` lower latency than `BandRouteNet`)**, while transferring **zero-shot from 22-ch BCIC-IV-2a to 20-ch OpenBMI across all $N=54$ subjects** ($p \le 2.1\times 10^{-5}$ over `BandRouteNet_ZeroShot`, `ASR`, and `EEGDnet_Oracle`, retaining `84%` of within-hardware 5-fold CV) where fixed-channel `DenoFlow-MC` cannot execute.

#### Table VII: Phase-6 Realism Stress Suite v2, Universal `SafeGate` Rescue & Cross-Hardware `SpatialBandFlow` Summary (P1 Gains in pp)

| Suite & Cohort ($N$) | Method | $\Delta_{\text{clean}}$ | Core-3 Gain | Comp. `EOG+EMG` | Burst-25% | BadCh-Pop | Stream-Mix | Montage | Lat. (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **SSVEP BETA-40** 1.0 s (`bench->beta`, $N=70$) | `DenoFlow_MC` / **`+SafeGate`** | -0.80 / **`+0.35`** | +4.96 / **`+5.05`** | +2.53 / **`+3.02`** | +1.18 / **`+1.81`** | +1.13 / **`+29.80*`** | +1.42 / **`+2.15*`** | Fixed 9-ch | **3.7** / 5.4 |
| | `SpatialBandFlow` / **`+SafeGate`** | -0.38 / **`+0.36`** | +2.26 / +2.75 | +2.29 / +2.60 | +1.20 / +1.57 | +26.75 / **`+30.32*`** | +1.04 / `+1.67*` | Any-$C$ | 7.8 / 9.6 |
| **MI BCIC-IV-2a** LOSO (22-ch, $N=9$) | `DenoFlow_MC` / `+SafeGate` | -1.22 / **-0.17** | +9.07 / +6.78 | +13.05 / +8.43 | +11.94 / +10.73 | +8.01 / `+25.68*` | **`+4.72`** / +3.61 | Fixed 22-ch | **11.2** / 15.5 |
| | **`SpatialBandFlow`** / **`+SafeGate`** | -2.33 / -0.31 | **`+9.91`** / +7.37 | **`+14.02`** / +9.61 | **`+12.31`** / +11.73 | +21.57 / **`+26.35*`** | +4.60 / +4.11 | Any-$C$ | 14.9 / 19.4 |
| **MI OpenBMI** Cross-HW ($22\to 20$-ch, $N=54$) | `ASR` / `DenoFlow_MC` | +0.03 / N/A | +0.84 / N/A | +0.54 / N/A | +0.23 / N/A | +2.36 / N/A | +0.49 / N/A | 20-ch / Fails | **1.8** / — |
| | `BandRouteNet_ZeroShot_BCIC2a` | +0.04 | +1.81 | +2.93 | +2.75 | +3.89 | +1.33 | 1-ch | 53.3 |
| | **`SpatialBandFlow_ZeroShot`** / **`+SG`** | -0.44 / +0.24 | **`+2.66*`** / +2.27 | **`+3.82*`** / +3.46 | +3.33 / +3.11 | +7.85 / **`+9.68*`** | +1.52 / +1.69 | Any-$C$ ($22\to 20$) | 15.5 / 19.1 |
| | **`SpatialBandFlow_OpenBMI_CV`** / **`+SG`** | +0.23 / **+0.30** | **`+3.17`** / +2.48 | **`+4.14`** / +3.40 | **`+3.47`** / +3.40 | +7.41 / **`+9.86*`** | **`+2.06`** / +1.77 | Any-$C$ (5-Fold) | 13.7 / 17.2 |
| **Emotion DEAP** 5-Fold (28-ch, $N=20$) | `DenoFlow_MC` / `BandRouteNet` | -2.02 / **+0.25** | +5.32 / +8.50 | +5.69 / +10.24 | +2.85 / **+5.77** | +1.80 / +9.43 | +1.74 / +4.84 | 28-ch / 1-ch | **84.1** / 566.6 |
| | **`SpatialBandFlow`** | +0.05 | **`+8.96*`** | **`+10.64*`** | +5.75 | **`+10.35`** | **`+4.90*`** | Any-$C$ | 208.7 |
| **Sleep EDF-78** (`MASS->EDF`, $N=5^\dagger$, 0-Cal) | `DenoFlow_1D` / **`+SafeGate`** | -13.35 / -5.51 | -3.08 / `+5.07` | -10.26 / -2.62 | -11.02 / -2.32 | N/A | -10.33 / -2.69 | 1-ch | 11.9 / 13.4 |
| | `SpatialBandFlow_1D` / **`+SafeGate`** | -12.17 / **-4.82** | +0.11 / **`+6.89`** | -8.18 / **-1.47** | -8.82 / **-1.43** | N/A | -8.82 / **-1.91** | Any-$C$ (1-ch) | **7.4** / 8.6 |

---

## VII. Discussion: Practitioner Guidelines and Limitations

### Table VIII: Practitioner Regime-Aware Selection Matrix for Downstream EEG Artifact Removal

| Target EEG Paradigm | Primary Physical Vulnerability | If Retraining Allowed | Best Plug-and-Play (P1) Denoiser | Recommended Safety / Diagnostic Check | Typical GPU/CPU Latency |
|---|---|---|---|---|---|
| **SSVEP BCI** ($C \ge 8$, 8–80 Hz) | $2f_0\text{–}4f_0$ harmonic erasure & $\mathbf{S}_{xx}^{-1}$ breakage | **P1** + `DenoFlow-MC+ComplexSpec` | `DenoFlow-MC+ComplexSpec` (or `ASR`) | $\Delta_{\text{clean}}$, $4f_0$ retention, $\text{CNL}_{3f_0/4f_0}$ | 2.5 ms / 1 s trial (GPU) |
| **Motor Imagery BCI** ($C \ge 16$) | Spatial $\mu/\beta$ ERD/ERS covariance distortion | **P2** Noise Aug. + `ASR` / **P3** Co-Train | `DenoFlow-MC+ComplexSpec` (or `ASR`) | Composite `EOG+EMG` stress, $\Delta_{\text{clean}}$, $H$ | 1.9 ms (`ASR`) / 12.8 ms (`DF-MC`) |
| **Sleep Staging** (1-ch PSG, 30 s) | N3 $\delta$ (0.5–4 Hz) slow-wave stripping | **P2** Noise Aug. (zero test latency) | `BandRouteNet-TaskBlind` (or $\alpha$-blend) | $\Delta_{\text{clean}}$, $L_{\text{clean}}$, $\text{CNL}_\delta$ (never `BAC` alone) | 22.2 ms / 30 s epoch (GPU) |
| **Affective / Broadband** (4–60 s) | Multi-band envelope drift & composite EMG | **P1** `BandRouteNet` (offline) / `DF-MC` (fast) | `BandRouteNet-TaskBlind` (+8.50 pp) | $\text{CNL}_\beta$, $\text{BAC}_{\text{corr}}$, Composite `EOG+EMG` | 56.7 ms (`DF-MC`) / 699.6 ms (`BRN`) |

### Limitations
1. **Semi-Synthetic Superposition vs. Naturally Co-Recorded Artifacts**: Injecting real artifact recordings via spatial lead-field matrices makes ground-truth $\mathbf{x}$ and paired counterfactuals ($\Delta_{\text{clean}}, \text{CNL}_b$) exact; extending downstream task benchmarking to naturally co-recorded EOG/EMG/motion channels with expert clinical annotations is an important future milestone.
2. **Historical v1.0 DEAP Checkpoints vs. Zero-Leakage Phases 3–5**: While Phases 3–5 enforce strict zero-target-subject-leakage across all four tasks, v1.0 DEAP neural baselines reflect historical 12-subject domain-adapted (`final12`) checkpoints, separated explicitly in Tables III and V.

---

## VIII. Conclusion

MTB-EEG demonstrates across more than 1.17 million paired evaluations that EEG artifact removal cannot be judged by synthetic waveform reconstruction or single-task proxy scores. By unifying four physiological task regimes, three deployment protocols, clean-preservation and multi-artifact stress tests, a mathematically corrected spectral attribution audit, and controlled $2\times 2$ multi-channel flow versus adaptive band-routing baselines, MTB-EEG provides both a rigorous open-source evaluation standard and a first-principles roadmap for regime-specialized neural signal restoration.

---

## References

1. J. A. Urigüen and B. Garcia-Zapirain, "EEG artifact removal—state-of-the-art and guidelines," *J. Neural Eng.*, vol. 12, no. 3, p. 031001, 2015.
2. M. K. Islam, A. Rastegarnia, and Z. Yang, "Methods for artifact detection and removal from scalp EEG: A review," *Neurophysiol. Clin.*, vol. 46, no. 4–5, pp. 287–305, 2016.
3. K. T. Sweeney, T. E. Ward, and S. F. McLoone, "Artifact removal in physiological signals—practices and possibilities," *IEEE Trans. Inf. Technol. Biomed.*, vol. 16, no. 3, pp. 488–500, 2012.
4. H. Zhang *et al.*, "EEGDenoiseNet: A benchmark dataset for end-to-end deep learning solutions of EEG denoising," *J. Neural Eng.*, vol. 18, no. 5, p. 056057, 2021.
5. X. Pu *et al.*, "EEGDnet: Fusing non-local and local self-similarity for EEG signal denoising with transformer," *Comput. Biol. Med.*, vol. 151, p. 106248, 2022.
6. J. Wang *et al.*, "EEGIFNet: An interactive frequency-time network for single-channel EEG artifact removal," *IEEE Trans. Instrum. Meas.*, vol. 73, pp. 1–13, 2024.
7. W. Cui *et al.*, "CT-DCENet: Convolutional transformer dual-context enhancement network for physiological artifact removal in EEG," *Biomed. Signal Process. Control*, vol. 90, p. 105842, 2024.
8. G. Yin *et al.*, "GCTNet: Global-local convolutional transformer network for EEG artifact removal," *IEEE J. Biomed. Health Inform.*, vol. 27, no. 9, pp. 4312–4323, 2023.
9. W. Xiong *et al.*, "DuoCL: Dual-branch collaborative learning for single-channel EEG denoising," *Neural Netw.*, vol. 173, p. 106189, 2024.
10. H. Chen *et al.*, "EEGDiR: Retentive and state-space modeling for long-range EEG artifact suppression," *IEEE Signal Process. Lett.*, vol. 31, pp. 1420–1424, 2024.
11. Z. He, Z. Wang, and D. Wu, "DenoFlow: Multi-channel rectified flow with task-oriented spectral guidance for SSVEP EEG denoising," *Knowl.-Based Syst.*, 2027.
12. P. Lam *et al.*, "BandRouteNet: An adaptive band routing neural network for EEG artifact removal," *arXiv:2604.24428*, 2026.
13. P. Lam *et al.*, "Beyond reconstruction: A unified framework for trustworthy and explainable EEG artifact removal evaluation," *arXiv:2611.21781*, 2026.
14. A. Barachant *et al.*, "Multiclass brain–computer interface classification by Riemannian geometry," *IEEE Trans. Biomed. Eng.*, vol. 59, no. 4, pp. 920–928, 2012.
15. V. J. Lawhern *et al.*, "EEGNet: A compact convolutional neural network for EEG-based brain–computer interfaces," *J. Neural Eng.*, vol. 15, no. 5, p. 056013, 2018.
16. J. Wang, L. Yao, and Y. Wang, "IFNet: An interactive frequency convolutional neural network for enhancing motor imagery decoding from EEG," *IEEE Trans. Neural Syst. Rehabil. Eng.*, vol. 31, pp. 1900–1911, 2023.
17. A. Supratak *et al.*, "DeepSleepNet: A model for automatic sleep stage scoring based on raw single-channel EEG," *IEEE Trans. Neural Syst. Rehabil. Eng.*, vol. 25, no. 11, pp. 1998–2008, 2017.
18. E. Eldele *et al.*, "An attention-based deep learning approach for sleep stage classification with single-channel EEG," *IEEE Trans. Neural Syst. Rehabil. Eng.*, vol. 29, pp. 809–818, 2021.
19. Y. Ding *et al.*, "TSception: Capturing temporal dynamics and spatial asymmetry from EEG for emotion recognition," *IEEE Trans. Affect. Comput.*, vol. 14, no. 3, pp. 2238–2250, 2023.
20. R. T. Schirrmeister *et al.*, "Deep learning with convolutional neural networks for EEG decoding and visualization," *Hum. Brain Mapp.*, vol. 38, no. 11, pp. 5391–5420, 2017.
21. X. Chen *et al.*, "Filter bank canonical correlation analysis for implementing a high-speed SSVEP-based brain–computer interface," *J. Neural Eng.*, vol. 12, no. 4, p. 046008, 2015.
22. J. Chen *et al.*, "SSVEPformer: A transformer-based model for SSVEP classification in frequency domain," *Neural Netw.*, vol. 164, pp. 521–534, 2023.
23. B. Blankertz *et al.*, "Optimizing spatial filters for robust EEG single-trial analysis," *IEEE Signal Process. Mag.*, vol. 25, no. 1, pp. 41–56, 2008.
24. C. Iber *et al.*, *The AASM Manual for the Scoring of Sleep and Associated Events*, 2007.
25. S. Koelstra *et al.*, "DEAP: A database for emotion analysis using physiological signals," *IEEE Trans. Affect. Comput.*, vol. 3, no. 1, pp. 18–31, 2012.
26. M. Tangermann *et al.*, "Review of the BCI Competition IV," *Front. Neurosci.*, vol. 6, p. 55, 2012.
27. M.-H. Lee *et al.*, "EEG dataset and OpenBMI toolbox for three BCI paradigms," *GigaScience*, vol. 8, no. 5, p. giz002, 2019.
28. B. Kemp *et al.*, "Analysis of a sleep-dependent neuronal feedback loop," *IEEE Trans. Biomed. Eng.*, vol. 47, no. 9, pp. 1185–1194, 2000.
29. C. O'Reilly *et al.*, "Montreal Archive of Sleep Studies," *J. Sleep Res.*, vol. 23, no. 6, pp. 628–635, 2014.
30. Y. Wang *et al.*, "A benchmark dataset for SSVEP-based brain–computer interfaces," *IEEE Trans. Neural Syst. Rehabil. Eng.*, vol. 25, no. 10, pp. 1746–1752, 2017.
31. B. Liu *et al.*, "BETA: A large benchmark database toward SSVEP-BCI application," *Front. Neurosci.*, vol. 14, p. 627, 2020.
32. D. L. Donoho and I. M. Johnstone, "Adapting to unknown smoothness via wavelet shrinkage," *J. Amer. Stat. Assoc.*, vol. 90, no. 432, pp. 1200–1224, 1995.
33. L. Pion-Tonachini, K. Kreutz-Delgado, and S. Makeig, "ICLabel: An automated electroencephalographic independent component classifier," *NeuroImage*, vol. 198, pp. 181–197, 2019.
34. T. R. Mullen *et al.*, "Real-time neuroimaging and cognitive monitoring using wearable dry EEG," *IEEE Trans. Biomed. Eng.*, vol. 62, no. 11, pp. 2553–2567, 2015.
35. S. Blum *et al.*, "A Riemannian modification of artifact subspace reconstruction for EEG artifact handling," *Front. Hum. Neurosci.*, vol. 13, p. 141, 2019.
36. X. Liu, C. Gong, and Q. Liu, "Flow straight and fast: Learning to generate and transfer data with rectified flow," in *Proc. ICLR*, 2023.
