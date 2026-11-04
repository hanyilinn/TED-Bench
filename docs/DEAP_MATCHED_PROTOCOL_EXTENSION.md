# DEAP 等预算解码器协议扩展

版本：`deap-matched-decoder-protocols-20261104`。规则及摘要分别保存在 `benchmark_v1/deap_protocol_extension.json` 和 `.lock.json`。

## 研究问题与证据边界

在固定任务数据、污染实例、去噪器权重及强度下，比较：

1. 干净训练的解码器遭遇污染后损失多少，插入去噪器能恢复多少；
2. 污染增强训练是否已足够，插入去噪器是否还有增量价值；
3. 解码器训练时适配同一去噪器后，系统表现及干净输入损伤如何变化。

旧三任务表已经完整，但 DEAP 原表只有 NA，不能回答第 1、3 问。当前 20 个被试及测试结果已查看，本轮是预先固定新计算规则的回顾性扩展，不是新的未见确认集。保留全部模型、四个 family、20 个被试及正负结果。

## 固定矩阵

- 20 个既定 DEAP 被试，V/A × TSception/DeepConvNet 四个 family；复用历史五折训练/验证/测试 trial ID。
- 3 个配对训练种子；每个“被试/family/seed/fold”的初始化在六臂完全一致。
- 六臂：FC、NA、DA_EEGDnet、DA_EEGIFNet、DA_SimpleCNN、DA_WaveletBayes。
- 1,440 个正式分片，每分片五折，共 7,200 个解码器检查点。
- 每折固定 120 epoch，batch 64，AdamW；每 family 内相同例数、相同优化器更新数，不使用早停。
- TSception lr=1e-3，DeepConvNet lr=5e-4；weight_decay=1e-4；dropout 分别 0.5/0.25。采用已有架构设置，不开展新超参搜索。
- 检查点仅由该臂验证输入上的 trial-level macro-F1 选择，固定类别 `[0,1]`，相同分数取最早 epoch。全部五折保存后才访问测试数组。
- 所有 family 统一为 50% trial replacement：每个被试 40 个 trial 预指定其中 20 个污染，其余干净；特定折训练子集的污染比例会围绕 50% 波动，但各臂/种子使用同一分配。消除旧 V_DC concat50 带来的额外训练样本数差异。
- 训练与验证伪迹池按既定原始片段 ID 隔离，测试使用第三个不相交伪迹池；保留完整 ID 清单并校验交集为空。
- DA 对每个训练/验证输入应用相应固定去噪器，包括未注入伪迹的输入。伪迹专用权重由事先分配的伪迹类别决定，不根据标签或表现选择。
- 去噪器使用原三模型任务适配权重及历史锁定 alpha；固定小波 alpha=1。不训练去噪器、不改变其参数或窗口。
- 测试仍为 EOG/EMG/ECG/Motion × −5/0/+5 dB。新缓存逐项匹配上一轮污染、去噪及干净保真数组哈希，避免协议间比较混入新污染实例。

## 对照与汇总

FC/NA 同时测试原污染输入和四种可选处理；NA 无须经过任何去噪器。DA 也测试原污染输入作为同权重部署消融，另外测试匹配去噪器及其干净输入处理结果。

报告 `C−N`、`D−N`、`D−N_FC`、`D_clean−C`、`D_DA−D_NA`。先合并五折的 40 个 held-out trial 预测计算 macro-F1，再在同一被试内平均条件与训练种子。统计单位是 20 个被试，不把窗口、折或种子当作新增独立样本。输出被试 bootstrap 区间，不追加确认性 p 值。

全部 1,440 分片及完整条件必须齐备才能生成正式扩展汇总。新表与旧表分开，不能拿新 DA 与旧 NA 的不同预算结果直接作公平比较。这里统一的是解码器预算，尚未消除去噪器历史预训练/适配预算差异。

## 执行与故障处理

```bash
python -m benchmark_v1.deap_extension_inventory \
  --controls-registry /path/to/previous/asset_registry.json \
  --controls-root /path/to/previous/full_r4 \
  --output /path/to/new/asset_registry.json

python -m benchmark_v1.queue_deap_extension \
  --registry /path/to/new/asset_registry.json \
  --output-root /path/to/new/run \
  --workers-per-gpu 3
```

自动执行：20 个被试缓存 → 7 个两 epoch 工程 pilot → 初始化/步数/覆盖验收 → 1,440 个正式分片 → 完整性验收 → 标准 CSV。

Pilot 为 sub02 的 V_TS 六臂与 A_DC 的 DA_WaveletBayes，均跑五折；写单独目录，绝不进入正式表。其分数不用于调整方案或筛选人群。Pilot 因实现问题失败时保留日志、修复后重新验证，不按测试效果改规则。

GPU 0–3 每卡默认 3 个 worker，至少 3,000 MiB 可用显存与 20,000 MiB 可用系统内存才启动新任务。同卡错峰启动并为装载期预留显存。通过输出根 `runtime_resources.json` 原子设置 `{"workers_per_gpu":4}` 可提高并发，减少至 1–2 也不改变实验结果定义。优先持续吞吐量，不保证每个 CPU 处理阶段 GPU 都满载。

四次失败停止派发，已运行任务正常结束。`STOP_AFTER_CURRENT` 可用于人工停止派发。完整缓存/分片会校验身份后复用；同身份未完成训练按已保存 fold 恢复，未完成 fold 从固定初始化重新运行。

全部 EEG 缓存、检查点、预测和表格留在本地/服务器。此流程仍依赖历史预处理数据及项目运行环境，不能宣称完成从公开原始数据开始的新机器独立复现。
