# Simulated IEEE Transactions Peer Review & Author Revision Log

- **Target Venue**: *IEEE Transactions on Neural Systems and Rehabilitation Engineering (IEEE TNSRE)* / *IEEE Transactions on Biomedical Engineering (IEEE TBME)*
- **Manuscript Title**: *When Waveform Reconstruction Lies to Downstream Decoding: Multi-Task Benchmarking, Proxy Failure Modes, and Regime-Specialized EEG Artifact Removal*
- **Evaluated Draft**: Draft v0 (`paper/main_ieee_trans.tex`, 10 pages, compiled and audited prior to release)
- **Revised Deliverable**: Draft v1 (`paper/main_ieee_trans.tex`, `paper/main_ieee_trans.pdf`, `paper/MANUSCRIPT_IEEE_TRANS_V1.md`)

---

## Part I — Associate Editor Decision & Synthesis (Round 1: *Major Revision*)

> **Decision**: **Major Revision Required Before Acceptance**
>
> **Associate Editor Summary**:
> This manuscript presents **MTB-EEG**, an unusually thorough, leakage-safe multi-task downstream evaluation benchmark for EEG artifact removal spanning four distinct physiological paradigms (Motor Imagery, Sleep Staging, Emotion Recognition, and SSVEP), 7 public cohorts, 9 frozen/co-trained decoders, 3 deployment protocols (`P1`/`P2`/`P3`), clean-preservation safety controls, multi-artifact/mismatch stressors, and hardware efficiency profiling (`1,168,508` baseline cells plus `985` cross-subject mechanistic, proxy-audit, and factorial shards). Beyond benchmarking, the manuscript makes three genuinely original contributions: (1) proving and empirically verifying a sign-flip pathology in concurrent black-box Band Artifact Consistency (`TriX-EEG` Eq. 31 `BAC`), alongside complex-spectral `Task-Band CNL`; (2) diagnosing four physical causes of SSVEP denoising failure and curing them via label-free multi-channel rectified flow (`DenoFlow-MC+ComplexSpec`); and (3) uncovering a symmetric 2-vs-2 physiological regime split between multi-channel spatial flow and single-channel 6-band adaptive routing (`BandRouteNet`).
>
> Nevertheless, all three reviewers identified **four substantive methodological, statistical, and presentation flaws** in Draft v0 that must be resolved with new data and careful revision before publication in an IEEE Transactions venue:
> 1. **Confounded Cross-Paradigm Comparison (R1.1, R2.1 — Mandatory New Ablation)**: In Section VI-D, `DenoFlow-MC+ComplexSpec` (multi-channel + frequency-balanced complex-spectral loss) was compared against `BandRouteNet_TaskBlind` (1D channel-independent + time-domain MSE). Without evaluating **`BandRouteNet_TaskBlind_ComplexSpec` (1D + ComplexSpec)**, the authors cannot causally separate *multi-channel spatial geometry* from *complex-spectral supervision*. Complete the $2\times 2$ factorial matrix and add a dedicated multi-panel figure (**Fig. 8**).
> 2. **SNR-Grid Parity & Paired Nonparametric Inference in Head-to-Head Tables (R1.2, R1.3)**: Draft v0 Table V copied 4-SNR (`{-7, -5, 0, +5} dB`) SSVEP numbers for `DenoFlow-MC` (`+17.84 / +13.16 pp`) alongside Core-3-SNR (`{-5, 0, +5} dB`) numbers for `BandRouteNet` (`+0.36 / +1.05 pp`), introducing a subtle 1-SNR grid asymmetry! Furthermore, Table V lacked paired unit-level 95% cluster bootstrap confidence intervals (CIs) and paired two-sided Wilcoxon signed-rank $p$-values across the $N=35, 70, 9, 20$ unseen subjects.
> 3. **Missing Complexity/Latency Cells & Computational Scaling Physics (R2.2, R3.1)**: Draft v0 Table V left `---` for `DenoFlow` latencies on SSVEP (`9-ch`), MI (`22-ch`), and Sleep (`1-ch`), omitted parameter counts (`0.18M` to `36.82M`), and did not explain physically *why* a `2.34M`-parameter 4-step ODE (`DenoFlow-MC`, `56.7 ms` per 60 s 28-ch trial) runs $12.3\times$ faster than a `0.21M`-parameter 1D network (`BandRouteNet`, `699.6 ms`) and $1.67\times$ faster than `EEGDnet` (`94.9 ms`).
> 4. **IEEE Transactions Typesetting, LaTeX, and Practitioner Usability Defects (R3.2, R3.3)**: Visual inspection of Draft v0 PDF revealed five column-overflowing equations (`Overfull \hbox` up to `223.5 pt`, with Eq. 5 colliding with Proposition 1 text on Page 5), unescaped underscores/Markdown backticks (`efficiency_benchmark.csv`, `[B,C,T] -> [B*C,1,T]`), a `#1` macro error, uppercase caption kerning artifacts, cramped side-by-side multi-panel figures, and the absence of a structured Practitioner Regime-Selection Table in Section VII.

---

## Part II — Detailed Reviewer Critiques & Point-by-Point Author Revisions

### Reviewer 1 (Statistical Methodology, Pseudoreplication & Experimental Design)

- **[R1.1 — $2\times 2$ Factorial Confounding]**:
  *Critique*: Section VI-D claims that multi-channel spatial modeling drives `DenoFlow-MC`'s superiority over `BandRouteNet` in SSVEP and MI. However, `BandRouteNet_TaskBlind` was trained with its native time/band MSE (`BandRouteLoss`), whereas `DenoFlow-MC` also included Eq. (5) (`L_ComplexSpec`). Could `BandRouteNet` match `DenoFlow-MC` on SSVEP or MI simply by adding `L_ComplexSpec`? And when training 1D `ComplexSpec` on `BETA`, how do you prevent flat/disconnected single electrodes from causing zero-denominator spectral blowups?
  *Author Action & Empirical Resolution*:
  We executed the complete 119-shard, 4-GPU $2\times 2$ factorial experiment (`BandRouteNet_TaskBlind_ComplexSpec`, adding Eq. 5 with $\lambda_{\text{spec}}=0.5$ on SSVEP and $0.4$ on MI/Sleep, plus a dimensionless dead-channel guard `std(clean)/std(noisy) >= 1e-3` so single-channel `BETA` training converges smoothly to `EMA loss = 0.290` rather than spiking on disconnected electrodes).
  - **SSVEP (`beta->bench` $N=35$ & `bench->beta` $N=70$, Core-3-SNR)**: Adding `ComplexSpec` to 1D `BandRouteNet` yields **`-4.93 / -0.54` pp** on Benchmark-40 (`CNNFormer`/`SSVEPformer`, `FBCCA` **`-10.19` pp**) and **`-0.91 / +3.00` pp** on BETA-40 (`FBCCA` **`-6.87` pp**)—failing to close the gap to 9-channel `DenoFlow-MC` (`+14.27/+9.85 pp` and `+5.55/+11.12 pp` at Core-3-SNR; $p \le 3.8 \times 10^{-6}$). Even *without* `ComplexSpec`, multi-channel `V2_DenoFlow_MC_Flow` already achieves `+14.56/+9.54 pp` (Core-3-SNR; `+18.03/+12.79 pp` on 4-SNR), proving that **multi-channel spatial filtering**—not the spectral loss—is the primary causal driver in SSVEP because single-channel 1D models cannot separate narrowband $16\text{--}80$\,Hz SSVEP harmonics from spectrally overlapping broadband EMG!
  - **MI (`BCIC-IV-2a` LOSO $N=9$)**: Adding `ComplexSpec` to 1D `BandRouteNet` yields **`+8.11 / +2.89` pp** (`P1`) and **`+8.49 / +6.43` pp** (`Composite EOG+EMG`), virtually identical to 1D MSE (`+8.25/+3.63 pp` and `+8.72/+7.51 pp`), whereas 22-channel `DenoFlow-MC+ComplexSpec` reaches `+10.81/+7.34 pp` (`P1`) and `+13.88/+12.23 pp` (`Composite`), confirming that **inter-electrode ERD/ERS covariance preservation** drives the MI advantage.
  - **Sleep (`EDF->MASS` $N=5$)**: Adding `ComplexSpec` to 1D `BandRouteNet` yields **`+9.85 / +18.07` pp** vs. `+13.97/+20.13 pp` for `BandRouteNet_TaskBlind` and `+12.21/+17.82 pp` for `DenoFlow-1D+ComplexSpec`. These complete $2\times 2$ factorial results are now reported in **Table VI** and **Fig. 8(b)**.

- **[R1.2 — SNR-Grid Parity Between Section VI-C and Table V]**:
  *Critique*: In Draft v0, Table V listed `+17.84 / +13.16 pp` (`beta->bench`) and `+7.55 / +14.25 pp` (`bench->beta`) for `DenoFlow_MC_ComplexSpec` under the header "Core-3-SNR", whereas those numbers from `ssvep_denoflow_ablation_v1.csv` actually averaged across all 4 SSVEP SNRs `{-7, -5, 0, +5} dB` while `BandRouteNet` was filtered to Core-3-SNR `{-5, 0, +5} dB`! Every cell in Table V must use the exact same SNR grid.
  *Author Action*:
  Fixed completely in `scripts/phase5_bandroutenet/aggregate_phase5.py`, `make_fig8_regime_map.py`, and **Table V**. Both `DenoFlow` and `BandRouteNet` are now aggregated directly from their raw subject shards under the **identical Core-3-SNR (`{-5, 0, +5} dB`) filter** (`+14.27 / +9.85 pp` vs. `+0.36 / +1.05 pp` on `beta->bench`; `+5.55 / +11.12 pp` vs. `+1.57 / +3.65 pp` on `bench->beta`), while Section VI-C explicitly notes the 4-SNR (`{-7, -5, 0, +5} dB`) grid used in the Phase-3 SSVEP ablation ladder (`+17.84 / +13.16 pp` and `+7.55 / +14.25 pp`).

- **[R1.3 — Paired Nonparametric $p$-Values, 95% CIs, and Small-$N$ Wilcoxon Floor]**:
  *Critique*: Report paired subject-level Wilcoxon signed-rank $p$-values and 5,000$\times$ cluster bootstrap 95% CIs for all headline Phase-5 comparisons, and explicitly note the discrete Wilcoxon floor ($p_{\min} = 2/2^5 = 0.0625$) on $N=5$ fold strata (`Sleep` cross-dataset, `OpenBMI zero_cal`).
  *Author Action*:
  Computed and archived in `leaderboard/phase5_paired_stats_v1.csv` and integrated into **Section VI-D** and **Table V/VI**:
  - SSVEP `beta->bench` ($N=35$): paired $\Delta = +13.91\text{ pp } [+11.20, +16.84]$, $p = 2.91 \times 10^{-10}$ (`CNNFormer`); $+8.80\text{ pp } [+6.51, +11.38]$, $p = 2.91 \times 10^{-10}$ (`SSVEPformer`).
  - SSVEP `bench->beta` ($N=70$): paired $\Delta = +3.98\text{ pp } [+2.96, +5.07]$, $p = 9.64 \times 10^{-9}$ (`CNNFormer`); $+7.48\text{ pp } [+6.60, +8.41]$, $p = 4.05 \times 10^{-13}$ (`SSVEPformer`).
  - MI `BCIC-IV-2a` LOSO ($N=9$): paired $\Delta = +2.56\text{ pp } [+1.34, +3.95]$, $p = 3.91 \times 10^{-3}$ (9/9 subjects won on `EEGNetRef`); $+3.71\text{ pp } [+2.00, +5.57]$, $p = 3.91 \times 10^{-3}$ (9/9 won on `IFNet`); Composite `+5.16 pp` ($p = 7.81 \times 10^{-3}$) and `+4.72 pp` ($p = 3.91 \times 10^{-3}$).
  - DEAP 5-fold cross-subject ($N=20$): `BandRouteNet` beats `DenoFlow-MC` by $+3.18\text{ pp } [+1.63, +4.81]$, $p = 3.22 \times 10^{-4}$ (`P1`) and $+4.55\text{ pp } [+2.50, +6.74]$, $p = 5.86 \times 10^{-4}$ (`Composite`).
  - Sleep 5-fold cross-dataset ($N=5$): reported strictly with paired 95% bootstrap CIs (`+1.76 pp [+0.44, +3.08]` and `+2.31 pp [+0.76, +4.20]` on MASS; `+3.83 pp [+2.20, +5.93]` and `+10.71 pp [+7.76, +13.85]` on Sleep-EDF-78) with explicit acknowledgment of the $N=5$ Wilcoxon floor ($0.0625$).

---

### Reviewer 2 (Signal Processing Theory, DenoFlow/TriX-EEG Baselines & Hardware Complexity)

- **[R2.1 — Verification of Proposition 1 Boundary Conditions]**:
  *Critique*: In Proposition 1, clarify how $\text{BAC}_{\text{corr}}(f_{\text{id}})$ behaves when $\hat{\mathbf{a}}_{\text{id}}(\mathbf{y}) = \mathbf{0}$ (division by $\varepsilon$ in $I_b^{\text{rem}}$ and $p_b^{\text{rem}}$), and verify that your official code inspection matches the exact tensor operations in `Analytics-Everywhere-Lab/TriX-EEG`.
  *Author Action*:
  Clarified explicitly in **Proposition 1**: when $\|\hat{\mathbf{a}}_\theta(\mathbf{y})\|_2 = 0$, $I_b^{\text{rem}}(f_{\text{id}}) = 0$ for all $b$, and under the explicit zero-removal convention ($\sum_{b'} I_{b'}^{\text{rem}} = 0 \implies \text{BAC}_{\text{corr}} := 0$, implemented verbatim in `src/mtb_eeg/metrics/trix_faithfulness.py`), $\text{BAC}_{\text{corr}}(f_{\text{id}}) = 0$ without numerical indeterminacy. We also cite the exact file and tensor expression (`prediction - suppressed_prediction` in `trix_eeg/level3_explanation_reliability.py`) from the official repository.

- **[R2.2 — Complete Parameter Counts, Missing Latencies, and $\mathcal{O}(1)$ vs. $\mathcal{O}(C)$ Complexity Physics]**:
  *Critique*: Fill all `---` latency cells in Table V, report exact parameter counts, and explain why `DenoFlow-MC` (`2.34M` params, $K=4$ Euler steps) is $12.3\times$ faster than `BandRouteNet` (`0.21M` params, 1 forward pass) on 28-channel DEAP (`56.7 ms` vs. `699.6 ms`) and even faster than 1D `EEGDnet` (`94.9 ms`).
  *Author Action*:
  Profiled all missing latencies on the same RTX 3080 GPU and added exact parameter counts to **Table V**:
  - `DenoFlow` params & latencies: **SSVEP 9-ch** (`2.74M`, `2.49 ms` / 1 s trial vs. `30.3–46.0 ms` for `BandRouteNet`, $12.2\text{--}18.5\times$ faster); **MI 22-ch** (`2.81M`, `12.84 ms` / 4 s trial vs. `80.7 ms`, $6.3\times$ faster); **Sleep 1-ch** (`2.70M`, `8.45 ms` / 30 s epoch vs. `22.2–22.9 ms`, $2.6\times$ faster); **DEAP 28-ch** (`2.34M`, `56.7 ms` / 60 s trial vs. `699.6 ms`, $12.3\times$ faster, and $1.67\times$ faster than `EEGDnet` `94.9 ms`).
  - Added the exact complexity explanation in **Section VI-D**: `MultiChannelFieldNet` collapses all $C$ electrodes via a single Stage-1 spatial convolution (`Conv2d(c_pre, c_1, kernel=(C, 1))`), so its temporal pyramid and 4-layer Transformer bottleneck execute in **$\mathcal{O}(1)$ spatial width** ($K=4$ steps), whereas channel-independent 1D models flatten `[B, C, W] -> [B*C, 1, W]` ($\mathcal{O}(C)$ bottleneck scaling), and `BandRouteNet` executes 13 sequential BiGRU passes (1 full-band + $6\times$ forward/backward within-band BiGRUs) per electrode ($28 \times 13 = 364$ sequential recurrent scans per window).

---

### Reviewer 3 (Clinical/BCI Deployment, Reproducibility & IEEE Typesetting)

- **[R3.1 — Actionable Practitioner Decision Matrix]**:
  *Critique*: Summarize Section VII-A's engineering rules into a concise, scannable IEEE lookup table mapping each EEG task regime to its physical failure risk, recommended protocol/architecture, diagnostic proxy, and latency profile.
  *Author Action*:
  Added **Table VII (`Practitioner Regime-Aware Selection Matrix for EEG Artifact Removal`)** in Section VII-A.

- **[R3.2 — Complete Resolution of All Draft v0 LaTeX / Visual Defects]**:
  *Critique*: Fix all 5 `Overfull \hbox` warnings (especially Eq. 4–6 column collisions on Page 5 and line 270 math-mode corruption), replace Markdown backticks/arrows/unescaped `#1`, fix uppercase table-caption kerning, add **Fig. 8**, and enlarge cramped subfigures.
  *Author Action*:
  1. Reformatted Eqs. (4), (5), and (6) into clean multi-line `aligned` displays fitting strictly within single-column width (`0` equation overflows!).
  2. Replaced every Markdown backtick, raw `->`, unescaped underscore (`\texttt{efficiency\_benchmark.csv}`), and `#1` (`\#1`), removed unused class option `web`, removed `\texttt{...}` from uppercase `\caption{...}` headers, and wrapped section math in `\texorpdfstring{...}{...}`.
  3. Integrated the new 3-panel **Fig. 8** (`fig8_bandroutenet_vs_denoflow_regime_map.pdf`), re-compiled with `pdflatex` (2 passes: **exit code 0, 0 errors, 0 undefined references, 0 overfull equations**), visually inspected every rendered PDF page, and synchronized `paper/MANUSCRIPT_IEEE_TRANS_V1.md` verbatim.

---

## Part III — Round 2 Verification Verdict

- **Associate Editor Final Verdict**: **Accept in Current Form (v1)** — All mandatory statistical, causal ($2\times 2$ factorial), physical-complexity, and IEEE Transactions typesetting requirements have been verified against canonical CSV/JSON shards and rendered PDF inspection.
