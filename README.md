# MTB-EEG
Task-Oriented Evaluation of EEG Denoising: A Multi-Task Benchmark of Downstream Recovery

当前研究范围：运动想象、睡眠分期、情绪识别。仓库保存代码和配置；论文、实验结果、原始 EEG、模型权重与运行环境在本地或实验服务器独立保存。

## 从哪里开始审阅

当前开发： [Benchmark v1 冻结规则与阶段验收](docs/BENCHMARK_V1.md)；[隔离环境小型评测入口](docs/QUICKSTART_V1.md)。`benchmark_v1/` 提供显式比较量、历史结果统一汇总、完整性约束与补充对照回放。正式发布仍须通过文档所列验收。

审查说明：[协议的实际实现与解释边界](docs/PROTOCOL_INTERPRETATION.md)；[2026-11-09 对抗性审查](docs/ADVERSARIAL_AUDIT_20261109.md)。这些说明记录证据限制，不等于三任务完整发布验收已经通过。

新增扩展：[−7 至 +2 dB 固定权重评测](benchmark_v1/SNR_EXTENSION.md)。复用 −5、0 dB 及全部已有权重，只补八档测试条件；包含四卡队列、缓存回收与完整覆盖验收，不改变原 v1 冻结规则。运行状态和验收结果需读取实际运行目录，不能根据 README 判断是否完成。

1. [项目结构与阅读顺序](docs/PROJECT_STRUCTURE.md)：三个任务的实际入口、公共模块、历史脚本的作用。
2. [复现与运行边界](docs/REPRODUCIBILITY.md)：依赖、数据、预训练权重、配置与测试要求。
3. [Git 使用说明](docs/GIT_WORKFLOW.md)：仓库来源、分支、提交范围和远程连接。
4. [第三方代码来源记录](docs/THIRD_PARTY.md)：已有来源与尚需核对的授权。

`runtime_source/` 是 2026-11-01 从实验服务器只读取得的源码快照，保留相对目录；原工作区的脚本继续留在原位置。实际实验在 Linux 服务器运行，部分脚本使用 `fcntl`、Bash 和服务器绝对路径，当前快照尚不是一键安装的软件包。

本机完整审计报告保存在 `audit/2026-11-01/REPORT.md`，它包含未发表结果，因此不纳入公开仓库。审计发现和后续修改应分别提交，避免改变历史实验的可追溯性。

## 源码结构

```text
runtime_source/       实验服务器源码快照：模型、数据加载、评测、实验入口
benchmark_v1/         冻结协议、统一入口、CPU/神经小型验收与标准结果汇总
remote_work/          历史睡眠汇总与服务器操作源码副本
server_snapshot/      2026-09 的历史情绪/DEAP 源码副本
*.py, *.sh            原工作区开发、分析、诊断和启动脚本
docs/                 代码审阅与复现说明
tools/                本次新增的审计、校验和 Git 清单工具
```

不能依据脚本文件名中的 `v2/v3/v4` 判断新旧。MI 的论文入口为 `run_mi_v2_artifact_eval.py`；它与旧 `run_benchmark_v4.py` 属于不同实验分支。运行前应核对任务、数据划分、训练协议、结果根目录和代码哈希。

研究主范围之外的 SSVEP、ERP、癫痫等旧代码保留为历史材料，不表示它们被纳入当前三任务论文。
