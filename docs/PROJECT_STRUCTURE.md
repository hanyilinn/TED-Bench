# 项目结构与人工审阅路线

本文件以 2026-11-01 的实际目录为依据。`runtime_source/` 保留服务器目录结构，根目录的历史脚本没有移动，避免破坏已有路径和实验记录。

## 先区分四类内容

| 位置 | 内容 | 如何使用 |
|---|---|---|
| `runtime_source/` | 从实际实验服务器下载的核心代码与实验代码 | 首选阅读；查清具体入口再运行 |
| 工作区根目录的 Python/Bash/协议 JSON | 本机开发和传输到服务器的历次脚本 | 查演变、冻结规则和失败分支；部分文件不能在当前位置直接运行 |
| `remote_work/`, `server_snapshot/` | 旧版服务器源码及历史汇总 | 历史对照；不能默认替换当前服务器版本 |
| `paper_outputs/`, `EEG_Artifact_Removal_Overleaf_20260916_185151/` | 结果证据与论文 | 本地保留，Git 排除；不是实验入口 |

## 核心模块

```text
runtime_source/
├── run_mi_v2_artifact_eval.py             当前论文 MI 评测入口
├── run_sleep_artifact_eval.py            睡眠训练与基础评测
├── run_sleep_attnsleep_residual_grid_v1.py  AttnSleep 回放/残差接口评测
├── denoisers/
│   ├── inference.py                     通用模型注册、权重加载与推理
│   ├── inference_finetuned.py           任务适配权重接口
│   ├── finetune.py                      任务适配训练支持
│   └── models/                         模型结构实现
├── tasks/
│   ├── mi_bci/                         BCIC-IV-2a 加载
│   ├── openbmi_mi/                     OpenBMI 加载
│   ├── sleep/                          睡眠记录、夜间/被试划分
│   ├── seed_emotion/                   SEED 系列支持
│   └── emotion/                        历史情绪支持
├── classifiers/
│   ├── external/                       EEGNetRef、IFNet 等适配
│   └── task_specific/                  睡眠等任务专用解码器
├── utils/
│   ├── noise_injector_v2.py             伪迹池划分、空间混合、SNR 控制
│   ├── denoising_windows.py             512 点窗口、50% 重叠与幅度恢复
│   └── prepared_cache_v4.py             缓存、数组哈希、原子写入
├── evaluation/metrics.py                信号和任务指标
├── protocols/                          历史统一运行协议
├── emotion_libeer/                     SEED/SEED-IV 图解码分支
├── experiments/                        DEAP、FACED、DeepSleepNet 等独立实验
├── analysis_mi_v2_artifact_eval/         MI 结果提取、统计、绘图源码
└── tests/                              数据/划分/指标/接口测试
```

## 推荐审阅顺序

### 1. 定义比较对象

先读 `runtime_source/run_mi_v2_artifact_eval.py` 的 `DENOISERS/PROTOCOLS/NOISE_TYPES/SNR_LEVELS`，再读 `runtime_source/analysis_mi_v2_artifact_eval/paper_figures/fig_common.py` 的 `RECOV_BASELINE`。

重点：frozen-clean、noise-augmented、denoiser-aware 是训练—部署协议；cross-session、zero-calibration 是划分/泛化设置。MI 的 DA 对照是 frozen-clean 的污染输入基线，必须解释为系统增益。P2 不经过去噪器也有完整的直接解码路径。

### 2. 数据与污染

阅读 `tasks/*/loader*.py`、`utils/noise_injector_v2.py` 与 `utils/denoising_windows.py`。核对被试/视频/夜间划分、训练与测试伪迹池、采样率、通道布局、全局 RMS SNR、窗长、幅度恢复与固定污染实例。

### 3. 去噪与下游模型

从 `denoisers/inference.py` 到 `denoisers/models/`。EEGIFNet 由 INet 与 MNet 两个权重组成，在统计时算一个模型。它本身含双向 GRU，因此不能把现有主比较概括成“完全没有循环结构”。去噪器与任务解码器是不同对象：EEGNet/IFNet 等属于下游解码端。

### 4. 按任务追踪完整调用链

| 任务 | 训练/评测入口 | 后处理/证据入口 |
|---|---|---|
| MI | `runtime_source/run_mi_v2_artifact_eval.py`；基础解码 `run_decoder_v2.py` | `runtime_source/analysis_mi_v2_artifact_eval/analyze_mi_v2_artifact_eval.py`、`paper_main_table_mi_v2.py`、`paper_figures/fig_common.py` |
| AttnSleep | `runtime_source/run_sleep_artifact_eval.py` → `run_sleep_attnsleep_residual_grid_v1.py` | `remote_work/extract_sleep_unified_v1.py` → `remote_work/build_sleep_unified_paper_artifacts.py` |
| DeepSleepNet | `runtime_source/experiments/deepsleepnet_full_grid_v1/run_sleep_deepsleepnet_residual_grid_v1.py` | 同一睡眠统一汇总；实验目录内 `analyze_deepsleepnet_paper_v1.py` 是早期单解码器分析 |
| SEED/SEED-IV | `runtime_source/emotion_libeer/run_baseline.py`、`run_artifact_split.py`，以及 `experiments/emotion_residual_alpha_v1/` | `remote_work/analyze_emotion_locked_confirmation.py`；冻结规则及会话分离 |
| DEAP 原确认 | `runtime_source/experiments/emotion_deap_v3_confirmation_20260926/code/run_emotion_deap_v3_confirmation.py`、同目录 `train_emotion_deap_crossfit_denoiser.py` | 对应冻结 amendment；本地 `audit_emotion_deap_v3_manuscript_source.py` 等审计 |
| DEAP 后加两模型 | `runtime_source/experiments/emotion_deap_rescnn_ct_exploratory_20260927/code/` | 本机 `paper_outputs/emotion_deap_rescnn_ct_exploratory_20260927/STATUS.md`，仅探索性 |
| FACED 开发 | `runtime_source/experiments/emotion_faced_v1_20260926/code/` | 原分配与发展阶段门槛；开发诊断不是已完成的外部确认 |

同一解码器名称在不同任务、划分或协议中不表示共享权重。DEAP 的“开发/确认被试分离”也不表示解码器跨被试零校准：确认被试仍各自训练视频试次层面的解码器。

### 5. 复核统计而非先看图

本机运行 `python tools/audit_benchmark_evidence.py` 可复算聚合结果。需要已有本地 `paper_outputs/` 和论文图源 CSV；仅克隆代码仓库时这些文件不随 Git 提供。

主比较中不纳入旧 SSVEP/ERP/癫痫、损坏的 float16 情绪缓存、未完成网格、FACED 失败前提下的外部确认，或不同预算的早期 v4 MI 结果。

## 后续物理重构建议

本次只建立导航与源码快照，不移动实验文件。后续可另开重构分支，将可复用部分提取成 `src/mtb_eeg/`，以 `configs/{mi,sleep,emotion}/`、`scripts/{train,evaluate,analyze}/` 和 `tests/` 分层。重构前需固定输入/预测/指标回归样本，保留历史入口兼容层，避免将路径整理与结果变化混在同一提交。
