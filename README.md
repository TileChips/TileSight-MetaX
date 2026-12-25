# TileSight C500 性能预测与校准

从冻结的 Program 复现 C500 算子预测，或为新 Program 准备带宽、驻留、启动及计算成本。当前交付支持至 `c500-auto/3.3`。**第一次使用，先跑一个用例，再看它的输入和计时范围。**

[快速复现](#快速复现) · [源码架构](#源码架构) · [各族预测误差](#各族预测误差) · [新用例实测与预测](#新用例实测与预测)

## 快速复现

在仓库根目录执行。只需同级的 [cases/](cases/) 和 [TileSight_c500_20261030/](TileSight_c500_20261030/) 两个目录。使用 Python 3.11+ 和已安装的 NumPy、SciPy，验收版本分别为 3.12.11、1.26.4、1.16.0。冻结重放只用 CPU，无需 GPU、TileLang、TileOPs 或外部工程脚本。

```bash
# 先验证一个 FP16 GEMM 代表用例
python -IB cases/replay.py --space representative198 --case gemm-ws-f16-8192

# 再验证一个原基线用例
python -IB cases/replay.py --space formal_current378 --case 001_add_s1_d1

# 两组全量重放，分别报告
python -IB cases/replay.py --all --jobs 4
```

首条命令应返回 `full_analysis_equal: true`，表示完整分析结果与发布记录一致。`gemm-ws-f16-8192` 按核心核 `_gemm_main_kernel` 的主体时间计分，预测 **6925.178205 µs**，归档实测 P50 为 **6219.008 µs**，APE 为 **11.3550%**。大矩阵的 CPU 重放可能需要几十秒或更久，终端等待时间不计入 C500 预测值。

|用例空间|如何选取单项|全量通过数|launch 数|MAPE|
|---|---|---:|---:|---:|
|[原基线 formal_current378](cases/formal_current378/)|[基线索引](cases/_replay/indexes/formal_current_index.original.json) 的 `case`，同目录名|378/378|378|21.037741%|
|[代表组 representative198](cases/representative198/)|[代表索引](cases/representative198/index.json) 的 `public_ops` 查官方 ID，再查 `cases_by_official_id`|198/198|222|25.777282%|

- 只跑一组可在 `--all` 后加 `--space representative198` 或 `--space formal_current378`。内存有限时用 `--jobs 1`。指定 `--output ../c500-replay-out` 可导出每项的 `analysis_result.json` 和评分摘要 `prediction.json`，输出路径须在仓库外且尚不存在。
- 打开 [gemm-ws-f16-8192](cases/representative198/gemm-ws-f16-8192/) 可看到 `program_snapshot.json`、`configuration.json`、原始预测和压缩的完整分析结果。配置保存架构、Options、Context 和适用的逐核预算。索引中的 `target` 指定取值字段、核名和计时范围。
- 两个空间分别冻结。198 项覆盖 180 个公开 Op，其中 89 项有 `baseline_case` 对应原基线，5 项经后续校准改变了预测。请按空间和 ID 对比，勿将两表相加作为独立样本总数。

<details>
<summary>校验文件、复算已有统计或恢复原始 378 项历史包</summary>

```bash
# 两目录交付的文件完整性、代表组摘要与边界检查
python -B cases/_replay/verify_delivery.py
python -B cases/test_replay.py

# 以下命令需要完整仓库
python -B tools/verify_share.py --full
python -B tools/test_share.py
python -B tools/compare.py --version formal_current378
```

`tools/compare.py` 只读取已有预测和实测表。要在原 378 项的历史运行环境中复现 Program、配置、分析、预测和 Perfetto 五份输出，按[历史包说明](cases/_replay/README.md)安装额外依赖，再运行以下命令。重放工作区须位于仓库外。

```bash
python -B cases/_replay/reproduce.py --version formal_current378 --all --jobs 4 --work-dir ../c500-history
```

[统一入口指南](cases/README.md) · [378 项逐案预测与实测](reference/current/reports/PREDICTIONS378.md) · [文件定位](docs/DIRECTORY_GUIDE.md) · [源码检查点](cases/_replay/indexes/source_checkpoint.json)

</details>

<details>
<summary>378 项的测量基线、校准记录与历史限制</summary>

- 原 378 使用 `measurement_l2_20261109_71d0ec89` 的合作者核心核 P50 汇总。以 `measurement.json`、`comparison.json` 和 [基线索引](reference/current/formal_current_index.original.json) 为准。旧 `report.json` 和包内 `measurement_evidence/` 留作溯源。原始逐轮样本不可据此还原，两个失败的 FP8 GEMM 配置仍排除。该批次 `strict_blind=FAIL_NOT_CERTIFIABLE`。
- [Direction 2 独立测量](reference/current/calibration/c500_bandwidth15_peak_20261120_6a58f1d2/) · [82 项对照](reference/current/publications/direction2/DIRECTION2_COMPARISON.json) · [37 组补测](reference/current/calibration/c500_bandwidth_ap_grid_20261121_a72c6e19/bandwidth_append37.csv) · [扩展验收](reference/current/calibration/c500_bandwidth_ap_grid_20261121_a72c6e19/EXPANSION_VERIFICATION.json)。[52 键带宽表](TileSight_c500_20261030/profiles/bandwidth_lookup15.json) 按活跃 AP 和 CTA 线程数匹配。热缓存读吞吐作为 L2 代理，可能包含 L1 服务。
- [归约 R7](reference/current/publications/c500_reduction79_publish_20261207_kdEULV1o/REPORT.md) · [归一化 R7 对照](reference/current/publications/c500_norm40_r7_rollback_20261209_ct1wOJOt/COMPARISON40.csv) · [撤回验收](reference/current/publications/c500_norm13_special_retire_20261209_p31bntFA/REPORT.md) · [逐元素和归约 R8](reference/current/publications/r8_launch_20261125/) · [BatchNorm 双遍缓存](reference/current/publications/batchnorm_s1_cache4_20261125/)
- [GEMM 时间线](reference/current/publications/gemm12_timeline_20261201/) · [卷积 22 项](reference/current/publications/c500_conv22_publish_20261207_cccc1f70/REPORT.md) · [池化 32 项](reference/current/publications/pool32_r8_20261130/DELIVERY_REPORT.md) · [149/150 池化专项](reference/current/publications/pool149_150_20261124/)

</details>

## 源码架构

从 [cases/replay.py](cases/replay.py) 看冻结输入如何进入后端。从 [backend/README.md](TileSight_c500_20261030/tilesight/c500_prediction/backend/README.md) 看新输入的证据格式和策略适用域。

```text
冻结 Program + configuration + manifest + target
    └─ load_frozen()  恢复原配置和原排程 ─────────┐
                                               ├─ Prepared → run() → ts.analyze()
新 Program + facts + Options/Context + target   │                       ↓
    └─ prepare()      按逐核证据选择校准 ────────┘      完整 AnalysisResult + 逐核结果 + 目标预测值
```

下表路径以 [适配库](TileSight_c500_20261030/) 为根。前端和后端均位于 `tilesight/c500_prediction/` 下。

|想了解什么|从哪里读|职责|
|---|---|---|
|如何表达算子|[frontend_for_c500/](TileSight_c500_20261030/tilesight/c500_prediction/frontend_for_c500/) · [29 个示例](TileSight_c500_20261030/tilesight/c500_prediction/examples/)|编译证据经 `compiler_frontend` 提取，`execution_ir` 表达执行语义，`program_builder` 构造 Program。`unified_workflow` 保留 V1 工作流|
|输入和输出如何衔接|[contracts.py](TileSight_c500_20261030/tilesight/c500_prediction/backend/contracts.py) · [replay.py](TileSight_c500_20261030/tilesight/c500_prediction/backend/replay.py) · [prepare.py](TileSight_c500_20261030/tilesight/c500_prediction/backend/prepare.py)|`LaunchDecision` 记录逐核决策，`Prepared` 保存有效执行输入，`PredictionResult` 提供完整分析和计分结果。冻结恢复不重新选择策略|
|如何选择硬件成本|[backend/](TileSight_c500_20261030/tilesight/c500_prediction/backend/) · [profiles/](TileSight_c500_20261030/profiles/)|`bandwidth.py` 选择 Direction 2 和流式预算，`residency.py` 判断驻留与 R7，`launch.py` 处理 R8。`compute.py`、`rounding.py`、`contention.py` 分别处理计算、舍入和服务竞争|
|时间是怎样算出的|[backend/analysis.py](TileSight_c500_20261030/tilesight/c500_prediction/backend/analysis.py) · [TS 核心](TileSight_c500_20261030/tilesight/modeling/program/)|`run()` 将有效配置交给 TS，检查预算、驻留与启动成本是否生效，再按 `target` 取值。引擎处理依赖、资源竞争和排程，R7 交错排程见 [r7_schedule.py](TileSight_c500_20261030/tilesight/modeling/program/r7_schedule.py)|
|如何核查策略边界|[后端测试](TileSight_c500_20261030/tests/c500_prediction/backend/) · [历史归档](TileSight_c500_20261030/tilesight/c500_prediction/old/)|测试包含准入、回退、费用归属和组合用例。`old/` 用于追溯旧实现|

### 用 Python 读取逐核结果

在仓库根目录执行。将 `case_id` 替换成代表索引中的其他 ID 即可切换用例。

```bash
python -IB - <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("TileSight_c500_20261030").resolve()))
from tilesight.c500_prediction.backend import load_frozen, run

root = Path("cases/representative198")
case_id = "gemm-ws-f16-8192"
row = json.loads((root / "index.json").read_bytes())["cases_by_official_id"][case_id]
prepared = load_frozen(root / case_id, manifest=row["manifest"], target=row["target"])
result = run(prepared)
for name, launch in result.launches.items():
    print(name, "body_us", launch["body_us"], "total_us", launch["total_us"])
print(result.prediction_field, result.prediction_us, "us")
PY
```

`body_us` 为核主体时间。`total_us` 还包含配置中的启动和主机分派项。多核时按 `target.launch_names` 选择并求和，整个 Program 的时间可能包含核间间隔。

## 各族预测误差

下表为本分支冻结结果的复算参考值。每格为 **用例数 / APE 几何平均数**，横线表示该空间未收录这一族。每个用例等权计一次。同名家族在两组中的形状、实现和计时口径可能不同，表中两列不能用来计算校准收益。

|算子族|原基线 378|代表组 198|
|---|---:|---:|
|逐元素 Elementwise|192 / 12.06%|84 / 8.67%|
|归约 Reduction|80 / 14.99%|13 / 10.88%|
|归一化 Normalization|40 / 17.03%|15 / 20.14%|
|GEMM|12 / 8.35%|5 / 14.36%|
|卷积 Convolution|22 / 6.33%|10 / 10.50%|
|池化 Pool|32 / 10.15%|13 / 18.87%|
|Attention|—|14 / 27.75%|
|Linear Attention|—|7 / 22.36%|
|Mamba|—|8 / 30.39%|
|MoE|—|6 / 29.68%|
|量化 Quantization|—|9 / 19.90%|
|RoPE|—|3 / 11.21%|
|采样 Sampling|—|6 / 60.19%|
|Sequence Modeling|—|4 / 14.69%|
|Transform|—|1 / 25.00%|
|**全部用例**|**378 / 12.29%**|**198 / 13.91%**|

单项 `APE = 100 × |预测值 − P50| / P50`。对每组的逐项 APE 取几何平均。总行直接使用所有用例，不平均各族百分比。页首 MAPE 取算术平均。代表组按索引的 `family` 归类，MoE 包括原四族 5 项和新增 1 项。Transform 只有一个样本。以上是已知样本回顾，不代表新算子的精度保证。

<details>
<summary>从两份冻结索引复算上表（仅 Python 标准库）</summary>

```bash
python -IB - <<'PY'
import json, statistics
from collections import defaultdict
from pathlib import Path

base = json.loads(Path("cases/_replay/indexes/formal_current_index.original.json").read_bytes())["cases"]
rep = json.loads(Path("cases/representative198/index.json").read_bytes())["cases_by_official_id"]
# 以下编号上界仅适用于本版 378 基线已有的算子编号。
bounds = [(58, "elementwise"), (84, "reduction"), (107, "norm"),
          (120, "gemm"), (138, "convolution"), (150, "pool")]
for name, rows, key in [("formal_current378", base, "measurement_core_P50_us"),
                        ("representative198", rep.values(), "p50_us")]:
    groups = defaultdict(list)
    for r in rows:
        family = r.get("family")
        if name == "formal_current378":
            number = int(r["operator"].split("_")[0])
            family = next(label for upper, label in bounds if number <= upper)
        ape = 100 * abs(r["prediction_us"] - r[key]) / r[key]
        groups[family].append(ape)
        groups["ALL"].append(ape)
    for family, values in sorted(groups.items()):
        gm = 0 if 0 in values else statistics.geometric_mean(values)
        print(name, family, len(values), f"{gm:.2f}%")
PY
```

</details>

## 新用例实测与预测

离线重放从已冻结的 Program 开始。增加新算子需要在可运行目标实现的 C500 环境中采集设备活动，另行构建 Program。本仓库没有从任意算子名直接生成实测结果的通用命令。

### 1. 固定实现和计时范围

记录实现仓库与提交、C500 设备与软件版本、构造参数、输入 shape、dtype、stride、随机种子、实际分派符号及各次 launch 的 grid、block 和顺序。先与参考实现核对输出，保存容差和正确性结果。按实际分派建模，不能仅凭公开 Op 名推断内核。

|要对齐的实测量|预测字段|代表组数量|
|---|---|---:|
|单个核心核，按原计费协议取主体时间|`core_launch.kernel_body_s`|57|
|单个核心核，按原计费协议取总时间|`core_launch.total_s`|32|
|一次调用中指定生成核的时长之和|`sum_generated_launch.total_s`|26|
|一次公开调用内全部目标设备活动的时长之和，含归属该调用的辅助核|`sum_public_device_launch.total_s`|83|

### 2. 在 C500 上采样

1. 预热完成编译、分派和缓存准备。用原生 MCPTI 活动记录或能回溯 MCPTI 的 Kineto 记录设备起止时间。串行执行各轮，以调用边界和关联 ID 归属核，排除编译、主机等待、预热与缓存驱逐活动。
2. 需要复用四族排 L2 采样协议时，可按该批次的 500 次预热、100 次正式调用执行，每轮前后使用独立 32 MiB FP32 缓冲做容量驱逐并同步。记录所用设备的 L2 容量和冷热缓存条件，其他协议单独标注。
3. 逐轮检查核名、次数和顺序，将设备时长统一换成 µs。若一轮含多个核，先求该轮选中活动的时长之和，再对各轮求中位数。例如三轮分别为 `[2, 8]`、`[5, 3]`、`[8, 2]` µs，轮总时长为 10、8、10 µs，P50 为 10 µs。若先按核取中位数再相加，会误得 8 µs。活动之和可能与首尾时间差不同。保留逐轮原始记录和汇总脚本。

### 3. 生成新预测并独立验收

1. 保存同次编译的 TIR、MACA、LLVM、目标二进制和实际 launch 记录。参照 [Program 示例](TileSight_c500_20261030/tilesight/c500_prediction/examples/) 表达线程映射、访存、计算、依赖、同步和多核顺序。部分前端规则需要[解压 155 份核对材料](Tilesight_c500_compiler_frontend/README.md)。示例的参数域有限，换形状时重新核实执行语义。
2. 使用未排程的 Program 和与时延无关的 [facts 证据](TileSight_c500_20261030/tilesight/c500_prediction/backend/README.md)。R7 需同源 occupancy API 记录及 CTA 独立性正向证明。带宽、R8 和计算成本须核对适用域与费用归属，避免重复计价。以下展示已有输入时的 API 调用。

```python
from tilesight.c500_prediction.backend import prepare, run

prepared = prepare(program, facts=facts, options=options, context=context, target=target)
for d in prepared.launch_decisions:
    print(d.name, d.bandwidth_reason, d.r7_reason, d.has_plan, d.launch_reason, d.conflicts)
result = run(prepared)
print(result.prediction_field, result.prediction_us)
```

3. 将有效 Program、配置、目标字段、证据摘要、预测值和完整 AnalysisResult 冻结到新目录。用独立 CPU 进程经 `load_frozen()` 和 `run()` 重放，确认完整结果一致后，再按相同计时范围与 P50 比较。不要用目标时延反推成本，也不要覆盖现有两套冻结目录。

## 致谢

感谢以下社区和项目对本项目的支持：

- [tile-ai 社区](https://github.com/tile-ai/) 提供指导和支持。
- [TileSight](https://github.com/tile-ai/TileSight) 提供重要参考。
