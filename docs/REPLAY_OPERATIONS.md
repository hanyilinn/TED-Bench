# MI 对照回放：运行和验收

本入口读取既有实验的数据缓存和可信 checkpoint，不训练模型，不覆盖原 manifest。它依赖原运行环境，是历史结果修复工具；便携的 CPU 数据契约见 QUICKSTART_V1.md。

## 命令

在包含 `benchmark_v1/` 的代码目录，用原实验 Python 环境执行：

```bash
python -m benchmark_v1.replay_mi \
  --project-root /absolute/path/to/original/project \
  --source /absolute/path/to/original/project/results_mi_v2_artifact_eval/mi_bci/cross_session/A01/manifest.json \
  --output /absolute/path/to/new-controls/results_mi_v2_artifact_eval/mi_bci/cross_session/A01/manifest.json \
  --gpu 0

python -m benchmark_v1.queue_mi \
  --project-root /absolute/path/to/original/project \
  --output-root /absolute/path/to/new-controls \
  --gpus 0 1 2 3
```

实际运行环境记录为 Python 3.9.12、NumPy 1.25.2、PyTorch 2.8.0+cu128、SciPy 1.10.1、scikit-learn 1.3.0、PyWavelets 1.3.0。它与便携 CPU smoke 的独立环境不同；不能用仓库旧 requirements.txt 假装完整重建了服务器环境。

## 检查与新增量

1. 源结果必须完成，历史测试数组与标签按记录校验。
2. 解码器 pickle 的大小及 SHA256 必须匹配；只加载自己可信实验的 pickle。
3. 预测、污染、指标等核心代码必须符合记录的哈希。
4. 窗口代码已知唯一例外：后来增加了默认关闭的 fine-tuned `window_batch` 分支。代码检查确认 generic 路径不启用它；程序仍要求每个模型、每类伪迹、每个划分的 0 dB 去噪结果与历史数组哈希完全相同。失败即停止，不以“分数差不多”代替。
5. 全部 clean 解码分数与 FC/NA noisy 基线必须复现；全部 12 条件污染数组和空间混合哈希必须一致。
6. 新增 DA 原污染输入预测、每个伪迹专用去噪器的 clean-through-denoiser 分数、固定 WaveletBayes 的 P1/P2 结果及信号指标。

每个新 manifest 保留原 source 哈希、worker/classical 实现哈希、规则哈希、历史输出一致性检查以及运行环境。不同实现版本不能覆盖未完成的旧身份结果。

## 固定小波参照

v1 使用每通道 db1、最大可用分解层数、每层 soft BayesShrink、最细层 MAD 噪声估计。逐通道独立，不根据测试标签选择阈值，也不做额外幅度标准化。它不是对旧 v4.1 `skimage.denoise_wavelet` 默认参数的逐位复刻；旧 v4.1 分数不合并。

批量实现仅将独立迹线向量化，保留参数和每条迹线统计；在本机 PyWavelets 1.6.0 与服务器 1.3.0 均通过 scalar/vector 一致性测试。早期已完成的 scalar 结果保留原实现哈希。

## 队列

每张 GPU 同时一个 worker，至少 4.5 GB 空闲显存才启动。每个分片有文件锁，状态与日志持续落盘。累计四个失败后停止继续派发，已启动 worker 完成后退出；失败和未启动项留在状态表。

新版本支持在输出根目录创建 `STOP_AFTER_CURRENT` 来停止派发并让当前分片完成。不要终止其他项目进程。不同源码版本恢复前须检查输出身份；不能删除失败证据来冒充完整网格。

## 后续验收

两个主结果根目录应共完成 154 个补充 manifest，对应 77 个唯一划分。最终要求 770 个模型/解码器组合、9,240 个 DA 原污染对照单元完整，另外完成 clean 保真和 P1/P2 小波单元。历史主排名与新增传统控制排名分开保存；只有完整模型集合、完整人群和完整条件的分层才能生成控制排名。
