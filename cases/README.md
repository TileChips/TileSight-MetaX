# C500 两套冻结预测的离线重放

将整个 `cases/` 和 `TileSight_c500_20261030/` 放在同一父目录。在该父目录用 Python 3.11+ 运行。验收环境为 Python 3.12.11、NumPy 1.26.4 和 SciPy 1.16.0。统一入口不调用编译器、GPU、TileLang、TileOPs 或工程 run 脚本。已安装这两个 Python 数值库即可离线运行。

```bash
python -IB cases/replay.py --all --jobs 4
python -IB cases/replay.py --space formal_current378 --case 001_add_s1_d1
python -IB cases/replay.py --space representative198 --case fp8-quant --output ../fp8-replay
```

`--all` 默认分别运行两组。用 `--space representative198 --all` 或 `--space formal_current378 --all` 可只运行一组。`--output` 可选，指定交付树外尚不存在的目录。每项按空间和 ID 输出重新计算的 `analysis_result.json` 及统一口径的 `prediction.json`。后者是评分摘要，历史各版本的原始预测文件保留在用例目录。校验失败返回非零退出码。大用例内存不足时使用 `--jobs 1`。

|空间|索引和输入|验收结果|
|---|---|---|
|[formal_current378](formal_current378/)|[基线索引](./_replay/indexes/formal_current_index.original.json)，以基线目录名选择，按包摘要解析 Program 和配置|378 项，378 个 launch，MAPE 21.037741%|
|[representative198](representative198/)|[代表索引](representative198/index.json)，按 `cases_by_official_id` 选择。`public_ops` 提供 180 个公开 Op 的 ID 映射|198 项，222 个 launch，MAPE 25.777282%|

两组保留独立发布时点。198 项中有 89 项列出 `baseline_case`，其中 5 项预测随校准更新。其余 109 项在此基线中没有对应目录。不要按 Op 名合并、用一组输入覆盖另一组，或把两组总数当作独立样本数。

## 冻结输入与严格验证

- 统一入口从当前适配库导入 `load_frozen` 与 `run`，不重新执行自动校准。仅将 Program、有效配置、哈希清单和取值口径交给后端。每项完整 AnalysisResult 做严格 JSON 比对，核对计分字段和微秒值，再按归档 P50 计算 APE。不会复测硬件，也不会使用 P50 调整预测。
- 基线读取 `_replay` 内容索引的原始字节。核心核按归档的 body 或 total 计时。原有 [完整历史包重放](./_replay/README.md) 另行保留，可核对原版 worker、五份完整输出与 Perfetto。这条历史路径有额外的发行包元数据要求。
- 代表用例的每个官方 ID 目录包含 `program_snapshot.json`、`configuration.json`（含架构、Context、Options 及已冻结的逐核预算）、原始 `prediction.json` 和 `analysis_result.json.gz`。索引记录输入、原预测和解压后结果的 SHA256、计时范围、launch 顺序、P50、版本及实测来源摘要。四个指定时间线回归样例还包含 `perfetto.json.gz`。本组交付覆盖预测重放，未附原始 GPU 实测和编译工程。
- 代表组按核心核 body 57 项、核心核 total 32 项、生成核序列 26 项、完整公开调用设备活动之和 83 项取值。MAPE 为各自空间内逐 ID 等权统计。结果为历史回顾，不代表未知算子验证。

## 交付检查

```bash
python -B cases/_replay/verify_delivery.py
python -B cases/test_replay.py
```

第一条校验两个目录的交付文件、活动源码及基线冻结对象，第二条核对代表组索引、输入输出摘要、两组交集及错误检测。执行完整预测请使用页首命令。
