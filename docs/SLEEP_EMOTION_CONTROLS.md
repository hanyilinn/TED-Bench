# 睡眠与情绪补充对照（2026-11-03）

本轮落实冻结规则中的 Identity、WaveletBayes 和干净输入保真检查。范围与执行细节见 `benchmark_v1/amendment_002.json` 及其 SHA256 lock。原始结果只读，新结果使用独立目录；不训练、不搜索超参数、不根据结果删模型或被试。

## 范围和公平比较

| 任务 | 冻结范围 | 新增对照 |
|---|---|---|
| 睡眠 | AttnSleep / DeepSleepNet 各 191 划分；五模型；四伪迹；三 SNR | generic/residual 两接口的 clean 保真；P1/P2 Identity 与固定小波 |
| DEAP 情绪 | 原三模型、20 确认被试、四 family、已有 NA 解码器 | 同一任务适配权重及原 alpha 的 clean 保真；Identity 与固定小波 |

睡眠小波作用于与解码器一致的 100 Hz 输入：经过历史 100→256→100 往返后的 clean/noisy。generic 使用完整小波输出，residual 沿用 AttnSleep=0.5、DeepSleepNet=0.2；学习方法仍使用原 256 Hz 适配器。这是完整处理流水线的比较。

情绪小波在 128 Hz 的连续 trial 上运行，alpha 固定为 1；不借用某个学习模型的 alpha，也不在测试集搜索强度。学习方法仍使用各自已经冻结的模型/伪迹 alpha。五个 CV 解码器各自只预测自己的 held-out trials，汇总所有 40 个 trial 后计算二分类 macro-F1。

Identity 直接对应匹配解码器的原污染输入。没有新增 P3 传统方法训练，不能将这些结果标为 P3 传统基线。

## 验证和证据限制

- 先生成一次性 `asset_registry.json`，冻结源 manifest、checkpoint、关键代码和 DEAP 源文件摘要。已存在时拒绝覆盖。
- 睡眠使用最新正式 cohort 的 `current_noisy_sha256`，不混用更早旧网格波形。逐条件校验污染哈希，每模型/伪迹校验 0 dB generic 和 residual 精确哈希；清洁及 P1/P2 原污染分数必须复现。
- 历史睡眠批量大小可能为 16 或 8。只允许用这两个已知执行参数重建，并以精确数组哈希确定原执行方式；算法、窗口及评测人群不变。
- 睡眠 macro-F1 始终固定五阶段；缺失真实类别的 F1 计零，分母仍为五。
- DEAP 旧 manifest 未保存波形/权重摘要。本轮冻结当前文件，核对 trial 划分，并重放全部旧 clean/noisy/processed 指标（四 family，误差 ≤1e-7）。这不能追溯证明历史波形逐位一致，报告中保留限制。
- pilot 只检查 EOG、0 dB、EEGDnet，写独立目录；正式汇总会拒绝 pilot。正式网格不抽样、不截断条件。
- 失败保留在队列状态和日志中。四次失败停止继续派发，已启动进程完成；不终止其他项目作业。

## 运行命令

在历史运行环境、包含 `benchmark_v1/` 的代码目录中：

```bash
python -m benchmark_v1 inventory-controls \
  --project-root /path/to/project \
  --emotion-source-root /path/to/deap/source \
  --output /path/to/new-run/asset_registry.json

python -m benchmark_v1 queue-controls \
  --registry /path/to/new-run/asset_registry.json \
  --output-root /path/to/new-run/pilot --pilot --gpus 0 1 2 3

# 四个 pilot 全部通过后，正式队列使用另一输出目录：
python -m benchmark_v1 queue-controls \
  --registry /path/to/new-run/asset_registry.json \
  --output-root /path/to/new-run/full --gpus 0 1 2 3
```

默认每卡一个 worker；可通过 `--workers-per-gpu 3` 提高到四卡共 12 个并发，允许范围 1–4。调度只改变分片并发，不改变评测批大小、数据、权重、随机数或指标。默认至少 3,000 MiB 空闲显存、20,000 MiB 可用系统内存才派发；每轮最多启动一个进程，同卡启动间隔至少 30 秒，并为前 90 秒仍在装载的进程预留显存。资源门槛控制新任务启动，不终止已运行任务。

可指定 `--runtime-config /path/runtime_resources.json`，文件内容如 `{"workers_per_gpu":3}`；降低值只减少后续派发。原子替换该文件，避免读取到写入中的 JSON。任务交错安排，空出的槽位领取下一任务。队列使用文件锁，支持完整分片跳过及同身份未完成分片恢复；创建 `STOP_AFTER_CURRENT` 可停止继续派发。升级调度器时先等现有 worker 正常完成、队列释放锁，再移除停止标记并恢复同一输出目录，防止重复运行。

状态在输出根的 `queue_status.json`，每分片有 `manifest.json` 和 `manifest.log`。正式共 402 个分片。全部完成后，预期：睡眠五模型 clean 保真 45,840 单元、小波任务分数 18,336 单元；DEAP 三模型 clean 保真 960 单元、小波任务分数 960 单元。clean 不因三个 SNR 被重复计数。

正式队列全部退出且无失败后自动生成 `acceptance.json`，核验完整条件/模型/协议和回放一致性。也可手动执行 `python -m benchmark_v1 accept-controls --registry ... --output-root ...`；缺失或无效返回非零退出码。

## 标准结果表

```bash
python -m benchmark_v1 report \
  --mi /path/to/registered/balanced_accuracy_long.csv \
  --sleep /path/to/registered/paired_cells.csv \
  --emotion /path/to/registered/subject_condition_effects.csv \
  --mi-controls /path/to/complete-mi-controls \
  --sleep-controls /path/to/new-run/full \
  --emotion-controls /path/to/new-run/full \
  --output /path/to/standard-report
```

输出补全的 `standard_results.csv`，以及独立的 `sleep_classical_results.csv`（24 分层）和 `emotion_classical_results.csv`（4 分层）。任何缺测模型/条件/划分均阻止对应传统对照排名；已有历史系统分数保持原值。数据、模型、结果和服务器资产清单不提交到 Git。
