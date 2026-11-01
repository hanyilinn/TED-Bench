# 原始波形分类器（TSception / DeepConvNet）

DGCNN / GCBNet 吃 DE-LDS 特征（每 1-s 窗压成 62×5 的 log 带功率）；这两个直接吃
**原始 62×200 uV 波形**。存在的理由：降噪器改变的是整段波形，DE 只留下 5 个汇总数，
用 DE 判定"降噪对信号做了什么"看不见波形层面的东西。

| | 输入 | 窗 | PACK | 参数量 | 已发表对照 |
|---|---|---|---|---|---|
| TSception | 62×200 波形 | 1 s | 1 | 22,316 | 有（`TSception_train.py:25-36`） |
| DeepConvNet | 62×200 波形 | 1 s | **2** | 172,103 | **无** |

## 1. 两个必须知道的架构约束

**DeepConvNet 吃不下 200 点窗。** 它的 `firstBlock` 是 (1,5) conv + (1,3)/3 pool，之后**还有 3 个**
同样的 block，时间轴被反复折叠：`200→196→65→61→20→16→5→1→0` → 崩。逐点扫得**最小可用长度 241**。
所以 `PACK=2`：相邻两个 1-s 窗沿时间轴拼成 400 点（`400→396→132→128→42→38→12→8→2`）。

选 2 不选 4 的理由：① 241 的下限有裕量；② 2 s 正好对上降噪器原生的 512@256(2 s) 窗，
分类器感受野与被研究的操作对齐；③ 训练样本只比 DE 臂少 2×（pack=4 会少 4×），而"样本量不足"
恰恰是威胁本 benchmark 结论的混淆项。`PACK` 是模块级常量并写进 manifest。

**打包必须按 trial 做。** indep 的 unit 是 15 个 trial 连成的 subject block，**各 trial 标签不同**，
跨 trial 打包会把两个标签缝进一个样本。`libeer_common.pack_windows/pack_labels` 因此只接受
单个 trial（`run_artifact_split` 的 `_unit_ready` 逐 trial 调用）。丢掉的对齐余数 ≤1 窗/unit，
且 `unit_nwin` 仍定义在**未打包**的 1-s 网格上，所以 `_variant_assignment` 与 DE 臂逐位一致。

**`build_dim` ≠ `input_dim`。** `model_cls(channels, D, n_classes)` 的 `D` 是**一个窗**
（wave 模型自己乘 `PACK`），而喂进去的张量时间轴长 `PACK` 倍。两者在 DE 臂和 TSception
（pack=1）上恰好相等，这正是错误得以静默的原因：传错不会在构造时报错，而是把 `lastLayer`
的 kernel 拟合到永远不会到达的长度，稍后在 `conv2d` 里以
"Kernel size can't be greater than actual input size" 死掉。两个模型类现在都在构造时拒绝它。

## 2. 干净域：`clean` vs `clean_rt` —— 本臂最重要的一个决定

降噪器管线里有一步 **200→256→200 重采样往返**（`resample_to_256` → … → `resample_to_200`）。
`noisy` 和 `denoised` 两个条件**都**走这一趟；`clean_rt` 也走。只有 `clean` 是**未动过的原始 uV**。

这一趟**不是中性换域**，而是一个低通滤波：

| 条件 | TSception dep part 1（SEED，200 ep，bs16）acc / macro-F1 |
|---|---|
| `clean`（未动过） | 0.4303 / **0.3854** |
| `clean_rt`（走过往返） | 0.5846 / **0.5157** |

单 part 上这看着像 **+13 pp macro-F1**，机制也讲得通（F3：往返在 raw 上 `max|d| = 368 uV`、
相对 max|x| 2.5%，**集中在眨眼瞬态**，原始单 trial 峰值 14,641 uV，压掉伪迹正好帮情绪分类）。

**但这个 +13 pp 不成立——它是 part 1 的噪声，45 part 全量跑完后消失了。** Stage 2 全量
（8 个 tag × 45 part，同 seed 2024、同超参、part 配对）实测：

| 分类器 | 数据集 | `clean` acc / mf1 | `clean_rt` acc / mf1 | Δacc（配对，n=45） | Δmf1 |
|---|---|---|---|---|---|
| TSception | SEED | 0.6432 / 0.6097 | 0.6274 / 0.5854 | **−1.58 pp**（sd 12.6，t=−0.84） | −2.44 pp（t=−1.14） |
| TSception | SEED-IV | 0.3614 / 0.3316 | 0.3753 / 0.3351 | **+1.39 pp**（sd 7.2，t=+1.30） | +0.35 pp（t=+0.30） |
| DeepConvNet | SEED | 0.6675 / 0.6273 | 0.6457 / 0.6036 | **−2.18 pp**（sd 7.4，t=−1.97） | −2.37 pp（t=−1.81） |
| DeepConvNet | SEED-IV | 0.3742 / 0.3408 | 0.3607 / 0.3290 | **−1.36 pp**（sd 11.1，t=−0.82） | −1.18 pp（t=−0.62） |

四个 cell **一个都不显著**（|t| < 2），量级是 **−2.2 … +1.4 pp**，而且**符号在 TSception 的
两个数据集之间就翻了**（SEED −1.58 / SEED-IV +1.39）。part 间 sd 是 7–14 pp，单个 part 靠
运气抖出 ±13 pp 完全正常——这正是本节早先自己写下的那句"单 part"警告兑现的样子。
所以"往返是低通、压掉眨眼瞬态、值 +13 pp"这条**作为普适命题被推翻**；F3 的波形量测本身没问题，
错的是把它外推到分类后果。

**结论没变，理由变了：grid 的 clean 仍然必须用 `clean_rt`**，但不再是因为"往返红利有 13 pp"，
而是因为 **noisy 与 denoised 两个条件都走了这趟往返**，只有 `clean_rt` 是同域对照；
用 `clean` 就是把一个与降噪器无关的域差混进 A1 的 Δ 里。被混进去的量级现在是 **~1.5–2.4 pp**
（不是 13 pp）——相对情绪臂的降噪器效应 −7.5 pp 仍然不可忽略，所以这个决定照旧，但它的
**赌注比原先记的小一个量级**，这一条必须改过来，否则后续分析会把 2 pp 的错配当成 13 pp 来防。
`clean` 保留为**已发表可比锚**（与 LibEER 的 `read_seed_raw` 逐位一致，见下）。

**DE 臂不需要这个区分**，这是实测的不是推断的：同一 trial 上

```
trial 0/1/2: DE (235,62,5) max|d|=0.005  mean|d|=0.0019  mean|x|=3.46  rel=0.056%
```

往返对 DE 特征只有 **0.056%** 的影响——`extract_de_lds` 后面跟的 0.3–50 Hz 带通把它抹掉了。
所以已发表的 DE 网格里 `clean`（未往返）与 `noisy`（往返）之间**不存在**域错配，
这是一个反过来的确认。波形臂没有这层带通，所以看得见。

> 附带结论：DE 臂的 `--clean-domain` 是 inert 的；波形臂的两份 clean **都必须跑**。
> 二者的差值是一个**必须报告**的对照量，不是噪声。

## 3. 运行方式

```bash
# 已发表可比锚（未往返，与 LibEER read_seed_raw 逐位一致）
python3 emotion_libeer/run_clean_anchor.py --model TSception --paradigm dep \
    --dataset seed --clean-domain clean --out-name TSception_trip0_dep_anchor_clean
# grid 域锚（往返）
python3 emotion_libeer/run_clean_anchor.py --model TSception --paradigm dep \
    --dataset seed --clean-domain clean_rt --out-name TSception_dep_anchor_clean
```

波形缓存布局与 DE 缓存逐字镜像（同一套 `condtag`、同一个 `s_sb_t` 命名、同样 per-trial 粒度）：

```
emotion_waveforms_v1[_seediv]/{condtag}/{s}_{sb}_t{t}.npy   (n_win,62,200)
    clean f32（要逐位可比）  /  noisy, denoised, clean_rt f16
```

`prepare_denoised_features.py --emit-windows` 负责物化；**守卫先查两个缓存**
（只在末尾"顺便存波形"会让重跑一个文件都不写）。

`--dataset seed` 对波形臂会被 `run_baseline.build_args` 拒绝，改用
`lc.libeer_dataset('raw')` → `seed_raw`；这不是换域，`build_args` 把 `{'seed','seed_raw'}`
映到同一个 preset/setting 族（`run_baseline.py:247`），split 几何与超参相同。

## 4. Stage-1 断言状态

| 断言 | 状态 | 证据 |
|---|---|---|
| A1 可比性 | ✅ **全量** | 从**源头**重算窗数 == 缓存 DE 窗数，SEED **675** + SEED-IV **1080** trial 全扫；另加真实数据上的逐 part 断言：两臂的 per-unit 标签与 train/val/test **索引集**逐位相同（两数据集） |
| A2 确定性 | ⏳ | `calculateOutSize` 的 dummy forward 消耗全局 torch RNG；构造前后紧邻 `setup_seed`，消耗量固定 ⇒ 可复现。待同命令重跑逐位比对 |
| A3 TSception 对照 | ✅ **两级都过** | (a) `clean` 域 part 1 = `0.4303 / 0.3854`，与 Stage 0（原生 `run_baseline.py --dataset seed_raw`）**逐位相同**（`0.43026706231454004 / 0.38541897379106677`）。(b) **45-part 均值复现已发表数字**（Stage 2 完成，见 §7）——SEED acc `0.6432` vs 发表 `0.6401`（Δ**+0.31 pp**）、mf1 `0.6097` vs `0.6053`（Δ**+0.44 pp**）；SEED-IV acc `0.3614` vs `0.3606`（Δ**+0.08 pp**）、mf1 `0.3316` vs `0.3277`（Δ**+0.39 pp**）。四个 cell 全部落在 **±0.44 pp** 内，且 **sd 也逐一对上**（0.1631 vs 0.1644、0.1891 vs 0.1851、0.1557 vs 0.1512、0.1570 vs 0.1508） |
| A4 DeepConvNet | ✅ | (a) **标签打乱对照**：只置换**测试侧**标签（同一 part 内置换标签不构成对照——dep 的 split 按 trial 分组，网络背下 11 个 train trial 再读回来就行），200 ep 后塌到 `acc 0.3214 / mf1 0.3151`，正落在 3 类随机水平 1/3 上 ⇒ 无泄漏、度量正确。(b) **同 split 邻值对照**：part 1 `acc 0.6518 / mf1 0.6328`，落在 DGCNN(0.5682) 与 GCBNet(0.6543) 的 acc 区间**内部**；mf1 比 DGCNN 高 14.8 pp、比 GCBNet 高 7.7 pp——注意 DeepConvNet 的 mf1 与 acc 几乎持平（0.6328 vs 0.6518），而 DGCNN 是 0.4846 vs 0.5682（重度多数类偏置），两者类别均衡性不同，不是同一回事 |
| A5 置换单测 | ✅ | 54/62 子集，与字面量**和**未改动的 LibEER 源码重算结果双向钉住 |
| A6 长度守卫 | ✅ | `DeepConvNetBench(62,200,3)` 可构造、`(2,62,400)` 前向通过；`PACK=1` 抛 `MIN_TIME` |
| A7 缓存回归 | ✅ | 缓存 `clean` 路径 == Stage 0 原生路径，同 part **逐位相同** |

`tests/test_wave_models.py` 38 passed / 1 skipped。

### 冒烟实测（dep part 1，SEED，`clean` 未往返域）

| 分类器 | 输入 | acc | macro-F1 | 200 ep 耗时 |
|---|---|---|---|---|
| DGCNN（DE，同 part 对照） | 62×5 DE | 0.5682 | 0.4846 | — |
| GCBNet（DE，同 part 对照） | 62×5 DE | 0.6543 | 0.5562 | — |
| TSception | 62×200 (1 s) | 0.4303 | 0.3854 | 613 s |
| DeepConvNet | 62×400 (2 s) | **0.6518** | **0.6328** | 264 s |

DeepConvNet 比 TSception 好在预料之内（2 s 窗 + 更深），但它**比两个 DE 分类器都不差**这一点
值得单独记：整段波形在这一个 part 上并没有输给 5 个带功率。

**成本修正**：DeepConvNet 200 ep 只要 264 s，比 Stage 4 预算里的 50–70 min/part **低一个量级**
（它 pack 后样本数减半、bs32 又比 TSception 的 bs16 少一半 batch）。Stage 4 的 GPU-h 估算需要重做。

### 往返效应的**符号是分类器依赖的**——单 part 上是，45 part 上不是（已结案）

part 1 上，同 part、同 seed、同超参、只换 clean 域，两个分类器的响应方向相反：

| 分类器 | `clean` mf1 | `clean_rt` mf1 | Δ |
|---|---|---|---|
| TSception | 0.3854 | 0.5157 | +13.0 pp |
| DeepConvNet | 0.6328 | 0.4896 | −14.3 pp |

当时标注的限度是"**单 part**，13–15 pp 落在 part 间波动（sd 0.21–0.25）内，方向差异未经多
part 确认"。**Stage 2 的 45 part 证实了这个限度是对的**：全量下两个分类器都缩到
−1.4 … −2.2 pp（TSception 在 SEED-IV 上还翻成 +1.39），一个都不显著，见 §2 那张表。
所以"DeepConvNet 的 2 s 窗靠瞬态/高频分类、所以低通伤它"这个解释**没有证据**——它当初依赖的
那 14.3 pp 本来就是噪声。

留下的结论只有一条，且与符号无关：**不能假定往返是中性或有益的**——`clean_rt` 作为 grid 域、
`clean` 作为已发表锚这一对**每个 cell 都必须跑**，`--clean-domain` 不能默认成其中一个了事。
（这条的形式仍然成立，但如 §2 所述，它的赌注已从 13 pp 降到 ~2 pp。）

## 5. 一个未定的解释性风险

两个波形分类器看的是**不同时长的窗**（TSception 1 s、DeepConvNet 2 s，由架构下限逼出）。
两者之间的 delta 是"不同模型 × 不同窗长"的 delta，**不能**读成纯粹的分类器差异。
manifest 逐分类器记 `window_samples`/`pack` 防止分析层把它们当成同一协议。

## 6. 吞吐：瓶颈是内存，不是 GPU

Stage 2 一开始是"一个 tag 一个进程"，8 个 tag 串行约 24 h。第一性原理上看这用错了资源：

- **不是 GPU 算力**。22k–172k 参数、(16,62,200) 的 batch，实测只有 ~50 it/s，
  瓶颈在每 batch 的 Python / DataLoader / optimizer 开销，即 **CPU**。单进程只吃满 1 核
  （`ps` 实测 98–99% CPU）。
- **不是显存**。每进程占用约 0.5–0.7 GB，GPU0/1 都有数 GB 空闲。
- **是主机内存**。`run_clean_anchor` 在 merge 成 part 之前先把整个 `3×15×NTRIAL`
  容器读进内存，对波形臂就是**整个数据集的浮点副本**：

| 条件 | 实测 RSS |
|---|---|
| SEED `clean`（f32，675 trial） | **8.4 GB** |
| SEED `clean_rt`（f16） | **4.9 GB** |
| SEED-IV（1080 trial，按 1.6× 外推） | ~13 / ~8 GB |

  10 个并发就要 ~70 GB，而机器 125 GB、已被其他任务用掉 63 GB 且 **swap 已满**。

所以 `shard_anchor.py` **按内存预算**而不是按 GPU 数量调度（`--mem-budget-gb`，默认 42），
以 part 为单位并行（`--chunk`）。队列按**剩余工作量降序**排（每个 tag 的 s/part 从它自己
已完成的 `done.json` 实测得到），这是经典的 LPT makespan 启发式。

**分片为什么安全**：`make_output_dir` 是 `tag/model/setting`，**不带 part 下标**，所以同一 tag
的两个分片会共用 `checkpoint-best` —— 而 `training.py:61` 结尾正是 reload 它来产出返回值
（FT pilot 就是这么坏掉 24/30 个 part 的）。现在每个 part 有独立的 `p{part}/` 子目录
**加上 `done.json` 完成标记**，且分片只写 `summary_p{lo}_{hi}.json`，`summary.json` 由
`merge_anchor_shards.py` 在所有分片到齐后重建（它会拒绝有缺口/有重叠/配置不一致/标记缺失的合并）。

**跳过的 part 不改变结果**：`uu.setup_seed(a.seed)` 在每轮开始前重设（`run_clean_anchor.py:235`），
所以一轮的 RNG 轨迹与之前跑过哪些轮无关。

**校验**：老的、没有标记的 run 用 `backfill_done_markers.py` 从日志的
`[round] part N/M done in Xs -> {...}` 行重建标记；重建值可与记录逐位对上
（DeepConvNet SEED `clean` part 1 重建出 `0.6517857142857143 / 0.6328048183501326`，
正是 A4(b) 表里那个数）。

## 7. Stage 2 结果：波形臂干净 baseline 全量（2026-09-15 完成）

8 个 tag（2 分类器 × 2 数据集 × 2 clean 域）全部 45/45 part，seed 2024，配置逐项对齐已发表协议
（TSception：SEED 200 ep / SEED-IV 300 ep，均 bs16、lr 1e-3、`tsception_seed_54` 通道序；
DeepConvNet：200 ep、bs32、`pack=2`、identity 通道序）。`clean_rt` 是 grid 域，`clean` 是已发表锚。

| 分类器 | 数据集 | 域 | acc | macro-F1 |
|---|---|---|---|---|
| TSception | SEED | `clean` | **0.6432 ± 0.1631** | **0.6097 ± 0.1891** |
| TSception | SEED | `clean_rt` | 0.6274 ± 0.1738 | 0.5854 ± 0.2033 |
| TSception | SEED-IV | `clean` | **0.3614 ± 0.1557** | **0.3316 ± 0.1570** |
| TSception | SEED-IV | `clean_rt` | 0.3753 ± 0.1499 | 0.3351 ± 0.1574 |
| DeepConvNet | SEED | `clean` | **0.6675 ± 0.1426** | **0.6273 ± 0.1695** |
| DeepConvNet | SEED | `clean_rt` | 0.6457 ± 0.1620 | 0.6036 ± 0.1928 |
| DeepConvNet | SEED-IV | `clean` | **0.3742 ± 0.1670** | **0.3408 ± 0.1643** |
| DeepConvNet | SEED-IV | `clean_rt` | 0.3607 ± 0.1736 | 0.3290 ± 0.1744 |

### 7.1 A3 达成：TSception 四个 cell 逐项复现已发表数字

| cell | 本仓 | 已发表 | Δacc | Δmf1 | sd 对照 |
|---|---|---|---|---|---|
| SEED acc | 0.6432 (±0.1631) | 0.6401 (±0.1644) | **+0.31 pp** | — | 0.1631 vs 0.1644 |
| SEED mf1 | 0.6097 (±0.1891) | 0.6053 (±0.1851) | — | **+0.44 pp** | 0.1891 vs 0.1851 |
| SEED-IV acc | 0.3614 (±0.1557) | 0.3606 (±0.1512) | **+0.08 pp** | — | 0.1557 vs 0.1512 |
| SEED-IV mf1 | 0.3316 (±0.1570) | 0.3277 (±0.1508) | — | **+0.39 pp** | 0.1570 vs 0.1508 |

四个 cell 全在 ±0.44 pp 内，**sd 也逐一对上**。这是 A3 的最终形态（part 1 的原生逐位对照是
它的 (a) 级，见 §4）。

### 7.2 一个顺带的诊断：DE 臂那 −6 pp 不在数据域里

同一个 62ch@200Hz 重算域、同一套 split 几何下：

| | 本仓重算域 | 已发表 | 差 |
|---|---|---|---|
| TSception（波形） | 0.6432 / 0.6097 | 0.6401 / 0.6053 | **+0.3 / +0.4 pp** |
| DGCNN（DE） | 0.7238 | 0.7878 | **−6.4 pp** |
| GCBNet（DE） | 0.7112 | 0.7680 | **−5.7 pp** |

波形臂**逐项复现**已发表数字，DE 臂低 6 pp。这把
`EMOTION_BENCHMARK_ADVERSARIAL_AUDIT.md` 记的那条硬伤**定位得更窄了**：−6 pp 不是重算域
（62ch@200Hz 的取数、下采样、trial 切分）造成的——若在域上，波形臂会一起低。剩下的嫌疑只有
**DE 特征提取（0.3–50 Hz 带通 + log 带功率）**或 **DGCNN/GCBNet 的实现/训练配置**。

**限度**：TSception 的"已发表"数字本来就出自 LibEER 自己的 `TSception_train.py`，所以这一行
更接近**自洽性核对**（同仓同口径重跑），而 DE 两行的已发表数来自别处。因此它证明的是
"**本仓的重算域与 split 几何不具备 6 pp 的破坏力**"，**不**等于"DE 臂的实现有 bug"——后者要
单独查。但它足以把"是数据的锅"这条排除掉。

### 7.3 下一步（Stage 3 / 4）

波形臂到这一步只完成了**干净 baseline**。真正回答"降噪对整段波形做了什么"的两步还没开始：

- **Stage 3 波形缓存**：`clean` / `clean_rt` **已全量物化**（SEED 675 + SEED-IV 1080，各两份，
  3,510 文件 / 22 GB）。缺 **noisy + denoised**：SEED 并集实算 **11,070 条记录**
  （1,845 noisy + 9,225 denoised，覆盖全部 45 个 `(session, subject)` 槽），SEED-IV 按 trial 数
  ≈×1.6。合计 **≈28,000 文件 / ≈190 GB / ~7 GPU-h**。并集与 DE 臂**逐条相同**
  （`split_needs` 与分类器无关，DE 臂已证明它够用）。
- **Stage 4 `frozen_clean` 网格**：96 split（45+45 dep、3+3 indep）× 2 分类器 = **192
  分类器×split**，每个 **73 个评估格** ⇒ **14,016 个新评估格**（对照 DE 臂已发表的 40,512 格）。
  单 split 成本**尚未实测**——DE 参照是 1,870 s（7 个协议训练 + 211 格），波形臂只训 1 个协议
  但要跑同样的前向，差异落在哪一侧必须量一次才知道。

**依赖是硬的**：Stage 3 不通，Stage 4 一行都跑不了（评估格要读 noisy/denoised 波形）。

### 7.4 Stage 4 开跑：三个会让它"看起来成功"的坑（2026-09-15）

Stage 4 于 2026-09-15 启动。上线前发现三处**都不会报错、只会静默给出空结果或删数据**的问题，
写在这里因为它们的形状是共通的：**一个"完成"声明，没有任何东西去核对它声明的是不是本次请求**。

1. **波形臂必须写自己的 result root**：`results_emotion_wave5` / `results_seediv_wave5`。
   `run_artifact_split.py` 的 manifest 是 `'results': {}` **从零重写、从不与旧 manifest 合并**，
   所以"在 DE 臂的根上补跑 TSception"不是**扩展**那次运行，而是**删除**它——45 个 split 的已发表
   DGCNN/GCBNet 数字会被 TSception 一个人替换掉。两臂共用 split 几何让这个手滑非常容易发生。
   现在 `run_artifact_split.py` 在开跑前检查：若已有 manifest 装着本次未请求的分类器，直接
   `SystemExit` 拒绝并指名道姓（实测拦下，manifest 未被触碰）。
2. **`split_complete` 曾经只问 `status` 和协议 scope，不问训练了哪些分类器**。二者都是**一次运行**
   的属性，不是**运行里那些分类器**的属性，所以已发表的 DE 臂 split 对一个波形请求同样报
   "complete"。后果实测：把波形网格指向 DE 根，调度器得到 **45/45 全完成、一个 split 都不训练、
   然后打印 DONE**。已加 `run_artifact_split.classifiers_covered()`，并把三处 skip 点
   （`run_artifact_split` 的跳过分支、`roll_dep_grid.split_complete`、`run_indep_seeds.split_complete`）
   全部改为同时要求分类器覆盖。DE 臂网格仍报 45/45，无回归。
3. **A3 的已发表对照走 `clean` 锚，不是 `clean_rt` 锚**。`clean_rt` 是 grid 的训练/评估域
   （因为 noisy/denoised 都走往返，只有 `clean_rt` 与它们同域），而"0.6401/0.6053"是在**未往返**
   的原始波形上发表的。曾误用 `clean_rt` 锚做这一步核对，得到一组虚假的 −1.3/−2.0 pp 偏差；
   换回 `clean` 锚后四个 cell 全部命中（§7.1）。

**两处覆盖缺口（都不是 bug，是计划漏了）**：
- **indep 的波形臂此前从未跑过**。`results_*_artifact5/indep/indep_{seed}` 里只有 DGCNN/GCBNet，
  之前误把"目录存在"读成了"波形臂跑过"。indep 没有独立的 anchor tag（DE 臂也没有
  `DGCNN_indep_anchor_clean`），它的锚就是 grid 的 `frozen_clean@clean` 格，由 Stage 4 补上。
- **SEED-IV indep 的波形缓存完全没被规划**。它不能复用 SEED indep 的 needs 换一个缓存根：
  `_variant_assignment` 走的是**累积窗数**，而 SEED-IV 一个 trial 的 1-s 窗数与 SEED 不同，
  于是 variant 单元和它们的 `(noise, snr)` 抽取都不一样。必须单独 `plan`（已补跑）。

**执行编排**：物化与网格都做成了链式（`/tmp/wave_smoke/chain_prep*.py`、`chain_stage4.py`），
按 `seed-dep → seediv-dep → seed-indep → seediv-indep` 的顺序，每个 stage 上线前先等它读的缓存
真正齐了。**`run_indep_seeds` 没有就绪轮询**：`run_artifact_split` 在预检失败时是退出码 0，
那个 watcher 会把它记成一次失败尝试，三次之后永久放弃该 seed——所以 indep 的 stage 必须由链
在外面挡住，不能在缓存没齐时抢先启动。
