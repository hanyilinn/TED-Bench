# 新环境小型评测入口

目前提供合成 CPU 集成测试、真实 MI + EEGNetRef 小型验收、以及现有真实结果的统一汇总。合成测试不需要数据集许可，不产生可发表 EEG 实验结论；完整五模型和三任务训练尚未完成独立环境验收。

## A. 独立环境安装

建议 Python 3.11。在仓库根目录执行：

Linux/macOS：

```bash
python -m venv .benchmark-venv
.benchmark-venv/bin/python -m pip install -r benchmark_v1/requirements-smoke.txt
source .benchmark-venv/bin/activate
```

Windows 命令提示符（cmd.exe）：

```bat
python -m venv .benchmark-venv
.benchmark-venv\Scripts\python -m pip install -r benchmark_v1\requirements-smoke.txt
.benchmark-venv\Scripts\activate.bat
```

以下命令应在仓库根目录和已激活的环境中执行。也可以不激活，直接把 `python` 替换为该虚拟环境解释器的完整路径。基础环境仅包含固定版本 NumPy 和 PyWavelets，不依赖服务器路径。统一入口为 `python -m benchmark_v1 --help`；每个子命令支持 `--help`，原模块入口继续兼容。

## B. 准备 → 评测 → 标准表

```bash
python -m benchmark_v1 synthetic --task mi --output outputs/raw_mi.npz
python -m benchmark_v1 prepare --input outputs/raw_mi.npz --output outputs/prepared_mi.npz
python -m benchmark_v1 smoke --data outputs/prepared_mi.npz --output outputs/smoke_mi
python -m unittest benchmark_v1.test_contract benchmark_v1.test_quickstart -v
```

批量验收三个任务（每个任务 72 个结果单元、24 个信号单元）：

```bash
python tools/run_v1_smoke_suite.py --output outputs/smoke_suite
```

该命令通过同一公共入口实际执行准备、评测和输出覆盖检查。`isolated_smoke_suite.json` 记录解释器和依赖版本；文件名本身不证明环境是新建的。

`--task` 可选 mi、sleep、emotion。输出：

- `standard_results.csv`：Identity/WaveletBayes × 三协议 × 四伪迹 × 三 SNR，共 72 个单元，包含所有统一比较量和输入哈希。
- `signal_results.csv`：信号 RRMSE 和 SNR 改善。
- `run.json`：数据/规则哈希、是否合成数据、实验用途。

示例解码器为固定频带特征最近质心模型，便于 CPU 集成测试；它不冒充论文中的 EEGNet、AttnSleep 或 TSception。采样率与片段长度须让各频带至少有一个 Fourier bin，否则明确报错，不能用 NaN 生成分数。示意伪迹也不冒充历史真实伪迹源。合成表禁止纳入正式排行榜。

## C. 自有真实数据的明确输入契约

准备一个无 pickle 的 `.npz`，包含：

| 键 | 要求 |
|---|---|
| X_train / X_validation / X_test | 有限浮点数组 `[样本, 通道, 时间]`，三部分同通道/时间维度，使用一致物理单位 |
| y_train / y_validation / y_test | 一维整数或字符串离散标签，与样本逐行对应；不能是 `[N,1]` 列向量 |
| group_train / group_validation / group_test | 一维字符串或整数，表示不得跨集合重叠的真实试次/记录/被试分组；三集合必须不相交 |
| sfreq | 正的标量采样率 Hz |
| classes | 一维整数或字符串固定标签全集；训练集必须覆盖全部标签 |
| task | 标量字符串 mi、sleep 或 emotion |
| synthetic | 必填标量布尔值；真实数据为 false，不接受字符串 `"false"` |

同一视频的多个窗口必须共用 group ID；同一记录的相关 epoch 也不能通过更名伪装成独立组。工具检查 ID 集合，不替作者判断 ID 是否真实。训练、验证和测试划分应由数据集协议事先确定。原始文件不可上传到仓库。

然后执行 `python -m benchmark_v1 prepare --input YOUR_DATA.npz --output outputs/prepared.npz` 与 `python -m benchmark_v1 smoke --data outputs/prepared.npz --output outputs/smoke_real`。该入口仍使用固定 CPU 参考解码器及示意污染，属于可运行的数据接口检查；正式真实伪迹源与论文神经网络路径需要下一步适配，不能由本入口替代。

CPU 示例的增强索引以固定种子独立于标签打乱，四类伪迹均被分配，并在每类中保留一部分干净输入。P2 和 P3 使用同一污染实例及替换掩码，P3 额外处理被替换的输入。2026-11-09 修正了旧示例中“偶数索引替换”遗漏两类伪迹的问题；这只更新工程示例，不改变正式实验结果。

## D. 汇总既有真实实验

```bash
python -m benchmark_v1 report --mi /path/balanced_accuracy_long.csv --sleep /path/paired_cells.csv --emotion /path/subject_condition_effects.csv --output /path/standard_report
```

输入就是项目结构文档指向的历史主表；可提供其中任一任务。缺少整个任务时会在 coverage.json 标明。MI 原表没有 DA 原污染锚点，不会用 FC 锚点填充 plugin_gain；完整回放目录通过 `--mi-controls /path/mi_controls` 接入。

结果包括 `standard_cells.csv`、`independent_units.csv`、`standard_results.csv`、`coverage.json` 和可读 README。所有统计结果留在本地/服务器，Git 不上传这些 CSV。

## E. 真实 MI + EEGNetRef 的隔离环境验收

已在原实验服务器之外的 Windows / Python 3.11 隔离环境跑通：真实 BCIC A01、EOG 0 dB、48/16/24 条训练/验证/测试试次、现有 EEGNetRef、Identity 与 WaveletBayes、P1/P2/P3，共六个结果单元。训练固定为两 epoch，仅验证接口；不得进入正式排名。

```bash
python -m pip install -r benchmark_v1/requirements-neural-smoke-win-py311.lock.txt
# 在拥有现有 cross-session 缓存与伪迹资源的机器上准备私有 fixture：
python -m benchmark_v1 prepare-mi --cache /data/mi-cache/A01 --noise-dir /data/artifacts --output /data/smoke/A01.npz
# 在新机器上使用该私有 fixture；代码来自仓库，所有数据路径显式传入：
python -m benchmark_v1 neural-smoke --data /data/smoke/A01.npz --output outputs/real_mi
python -m unittest benchmark_v1.test_contract benchmark_v1.test_data_paths
```

跨平台环境可先用 `requirements-neural-smoke.txt`；完整依赖锁只声明已验收的 Windows/Python 3.11 环境，不保证所有操作系统 wheel 均相同。默认 CPU；GPU 可显式指定 `--device cuda:0`。

fixture 生成器校验缓存数组哈希，保留同一个训练/验证划分，按预定每类数量取试次，使用分离的训练/测试伪迹池；不根据解码分数选样本。`noisy_*` 是来自真实伪迹源的预生成污染，神经 smoke 不使用示意伪迹。fixture 是私有 EEG 数据，不放入 Git。

路径回归检查覆盖 BCIC 加载器：显式 `data_dir` 的列举和加载均使用实例目录，即使默认数据树不存在也可工作。该修复不改变信号预处理或已冻结服务器回放版本。

## 尚未通过的正式发布验收

还需将数据集下载许可、原始文件到缓存的构建、真实伪迹源、五模型 checkpoint 获取与校验，以及睡眠/情绪神经解码接入统一配置系统。当前真实 MI 验收从已有缓存导出的 fixture 开始，不等于从公开原始数据下载开始的完整复现。真实学习型去噪器的独立环境验收也尚未完成。
