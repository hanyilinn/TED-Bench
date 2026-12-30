# TED-Bench v3 论文聚合

扫描区间（UTC） 2026-12-25T04:59:07+00:00 至 2026-12-25T05:59:51+00:00。
在项目根目录运行 `nice -n 19 python3 scripts/phase10_reviewer/aggregate_v30_paper.py`。
单进程、数值库单线程、GPU 不可见，只读原始 JSON 和 SSVEP split 元数据。每次重新扫描并覆盖同名表，进行中的分片以本轮枚举且成功校验的文件为准。NumPy 1.25.2，SciPy 1.10.1。

## 覆盖（方法数 × 每方法实际单元数，P1/P2 共用单元）

|任务|T2|Oracle|Blind|Classical|
|---|---:|---:|---:|---:|
|openbmi|19 × 54|19 × 54|18 × 54|3 × 54|
|ssvep_bench_deep|19 × 35|19 × 35|18 × 35|3 × 35|
|ssvep_bench_all|19 × 35|19 × 35|18 × 35|3 × 35|
|ssvep_beta_deep|19 × 70|6 × 70|6 × 70|—|
|ssvep_beta_all|19 × 70|6 × 70|6 × 70|—|
|mi|19 × 9|19 × 9|18 × 9|3 × 9|
|emotion|19 × 20|19 × 20|18 × 20|3 × 20|
|sleep|19 × 15|19 × 15|—|2 × 15|
|sleep_v1|—|—|12 × 5|—|

DEAP blind 尚未覆盖全部 DEEP19，按 19 个候选方法计 360/380，18 个满 20 人。SimpleCNN 20/20, ResCNN 20/20, EEGDnet 20/20, DuoCL 20/20, EEGIFNet 20/20, EEGDiR 20/20, GCTNet 20/20, CT_DCENet 20/20, STAND_Net 20/20, BandRouteNet 20/20, Diff_ADN 20/20, MTGNet 20/20, EORNet 20/20, MSTPNet 20/20, EDGeNet 20/20, BGMSCA 20/20, ASNet 20/20, DenoiseMamba 20/20。
19 是候选上限，18 个方法对应 360 个单元。旧版 blind_grid 的方法列表不含 EEGDfus，分母不代表已排队的任务数。
缺失方法不补零。manifest 中 expected_shards 是该数据集每方法的完整单元数，actual_shards 是 JSON 文件数，complete_shards 仅查状态，n_units 为最终采用数。missing_units 包含未通过校验的单元，missing_files 只列磁盘缺失。outside legacy panel 表示原实验面板未包含的组合。

## 输入与边界

- 以 v21 基准和配对统计为准。沿用 13 个深度方法，增加 EORNet, MSTPNet, EDGeNet, BGMSCA, ASNet, DenoiseMamba。新方法没有 v21 family 映射，沿用 Other。仅按白名单访问，排除 DenoFlow_1D、DenoFlow_MC、E4D 和 TaskEEGDiT。ASR 无单通道 Sleep。T2 为 clean-reg FT，T1 为分伪影 oracle，blind 使用每模型固定的源域所选 ckpt。
- Sleep 主结果用 decoder100_v2 的 100 Hz 校准，奇数折 01–29。核对每折两人的混淆矩阵及折间互斥，先合并计数再算五类 macro-F1，15 折等权。blind 的 12 个旧模型和四个 clean 运行的 13 个旧模型均为 nominal256 的 01–05 折，分别标为 sleep_v1 和 v1 calibration。另列 v30_sleep_v1_blind.csv，跨轨比较不混用两个版本。
- SSVEP 新增 Benchmark-40→BETA。BETA 的 oracle、blind 和 clean 仅有新增六种。classical 候选来自 phase10_reviewer/classical_snr10_ssvep_p2full，要求 inband_8_80_only、完整 10 SNR 及 v21 同名解码器。210 份中采用 0 份。面板键不兼容，缺 P1 和指定 P2，不用双解码器 P2 替代，留空。
- MI/OpenBMI 使用 cross_session 的 EEGNetRef、IFNet balanced_accuracy，Sleep 用 AttnSleep、DeepSleepNet macro_f1。P1/P2 分别读 frozen_clean/none 和 noise_augmented/none。DEAP 读 FC/NA 各 A_DC、A_TS、V_DC、V_TS 四个 macro_f1，按人等权。
- SSVEP 用 inband_8_80 和 sig_inband。Deep 的 P1 平均 CNNFormer 和 SSVEPformer 的 balanced_accuracy，All 再加入 FBCCA。P2 只取 noise_augmented/none/CNNFormer，两个 task 的 P2 相同。v30_ssvep_matched.csv 将 frozen_clean/none/CNNFormer 单独和 P2 配对展示，每方向只列一次，匹配 P1 单独校正。
- 每个单元先平均解码器，再平均 EOG、EMG、ECG、motion × −7 到 +2 dB 共 40 格，再对人或折等权平均。gain_pp 为去噪减带噪，clean_pres_pp 为处理后干净输入减原干净输入。EOG+EMG 仅用 −5、−2、0、+2 dB。per_artifact 的 clean 行 noisy_pct 指原干净分数。曲线每个 SNR 先在单元内平均四种伪影。信号指标沿用 v21 单伪影均值。空值为无数据或不适用。
- clean_ckpt_sensitivity 只读四个 clean-only 运行的 P1。blind_vs_oracle 仅取三轨都有的同版本模型和任务，各列保留本轨实际样本数，部分覆盖的 DEAP 不是同人配对比较。
- 效率取 T2 或对应 classical 的原始耗时，Sleep 按 epoch，参数空白表示原分片无参数计数。MI/OpenBMI 4 s，DEAP 60 s，Sleep 30 s。SSVEP JSON 未存时长，按 v21 load_ssvep_subject_bundle 的同一 results_ssvep_artifact_eval_win1p0/<dataset>/cross_block/<subject>/manifest.json 核对。ms_per_eeg_s 沿用 1 s 打分窗。计时实际覆盖整个 X_test，ms_per_denoised_eeg_s 另按每人 n_time/sfreq 归一后平均（Benchmark 35×6 s，BETA 15×3 s、55×4 s）。

## 推断与排名

- 配对单元增益使用 compute_v21_stats 的 5,000 次 percentile bootstrap，RandomState(42)，95% CI。旧 aggregate_v21_benchmark 默认 2,000 次，区间可能不同。正增益严格大于零。双侧 Wilcoxon 排除绝对值 ≤1e−12，少于 5 个非零差值时 p=1。Holm 按任务、协议及轨道校正，T2 与 classical 合并，holm_n 为实际方法数。p、q 保留精度。
- 复用 compute_rank_cgr 口径，按已发表精度（分数和增益两位、CC/RRMSE 四位）计算排名、CGR 与相关。main6 包括 MI、OpenBMI、DEAP、Sleep v2、两方向 SSVEP Deep，main5 去掉 BETA。每数据集增益降序并列取中秩，CGR 为 100 × gain_pp / (clean_pct − noisy_pct)。按可用数据集等权，缺项列入 missing_datasets。Friedman 只含覆盖全部数据集的方法。Kendall τb 对所有可用方法比较，平均秩取负使三项均越高越优。Spearman 仅用深度方法，各轨 P1 分开，n_models 标识实际覆盖。
- 在有效分片中要求全网格、指定键和有限分数，不以残缺格子凑均值。以下按目录和方法汇总校验问题，逐项见 manifest_completeness.csv。

- 3 个目录 × 方法组合，incompatible decoder keys p2_primary_CNNFormer,p2_primary_SSVEPformer (70)
