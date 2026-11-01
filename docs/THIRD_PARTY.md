# 第三方源码与发布检查

本次源码快照来自现有实验服务器，保留原文件中的引用、版权声明和许可证。下载快照不等于确认所有文件可对外再分发；本次没有给整套代码添加新许可证。

| 部分 | 现有来源线索 | 当前状态 |
|---|---|---|
| AttnSleep | `runtime_source/classifiers/task_specific/vendor/sleep/LICENSE_AttnSleep_MIT.txt` | 保留 MIT 许可证；发布时保持声明 |
| DeepSleepNet 及其他解码器适配 | 各模块头部、`vendor/` 与原项目引用 | 需核对上游 URL、版本与许可证是否齐全 |
| EEGDnet、EEGIFNet、CT-DCENet、DuoCL、GCTNet、EEGDiR | `runtime_source/denoisers/models/*.py` 中模型和原始来源说明 | 本次确认结构和文件存在，未完成逐文件上游许可证审计 |
| WaveletBayes | scikit-image 的 `denoise_wavelet` 和 PyWavelets | 调用安装包；细节见 `runtime_source/CLASSICAL_BASELINE_REFERENCES.md` |
| ASR | `meegkit.asr.ASR`，EEGLAB clean_rawdata 系列来源 | 调用安装包；环境版本说明存在差异，应核对运行 manifest |
| LibEER / 情绪图网络 | `runtime_source/emotion_libeer/`，各文件引用 | 尚需固定上游版本及许可证 |

当前公开仓库的发布清单应先由作者检查以上未完成项。原始 EEG、数据集再分发权和预训练权重许可另行管理，不由代码仓库许可证替代。
