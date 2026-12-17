# C500 正式 378 项 CPU 重放

在同一个交付根目录放置整个 `cases/` 和 `TileSight_c500_20261030/`。在该根目录执行以下命令。需要 Python ≥3.11，验收使用 Python 3.12；环境须提供 numpy、scipy、ml-dtypes、Cython、tileops 和 tilelang 的真实发行包元数据。验收 JSON 的 `environment_versions` 记录具体版本。CPU 重放使用 MCPTI P50 的既有实测绑定，运行时无需 GPU 或重新采样。

```bash
python -B cases/_replay/verify_delivery.py
python -B cases/_replay/reproduce.py --all --work-dir ../c500_replay_output
```

单项可使用同一入口，例如：

```bash
python -B cases/_replay/reproduce.py --case 001_add_s1_d1 --work-dir ../c500_replay_output
```

默认并行数为 4，可用 `--jobs 1` 到 `--jobs 16` 调整。工作目录必须与交付目录分开；每次运行创建新子目录，保留各项恢复的包、运行日志、输出和总表 `REPLAY_ACCEPTANCE.json`。全量结果应为 `planned=passed=378`，每项 `complete_outputs_equal` 有五个真值，分别核对 Program 快照、configuration、analysis_result、prediction 和 perfetto 的完整 JSON 内容。

正式预测从冻结的 Program 开始。复现下方结果只需本页列出的两项交付。若要从编译产物重新提取 IR、构建 Program，可额外取得 `Tilesight_c500_compiler_frontend/Tilesight_c500_compiler_frontend.tar.gz`，从交付根目录解压。

## 文件与解析方式

- `cases/formal_current378/<case>/package.json.gz` 给出冻结包的文件路径到原文 SHA256 的映射。可直接从 case 顶层阅读 Program 和快照，gzip 文件用 `gzip -dc 文件名 | less` 查看。
- `cases/_replay/indexes/` 保存路由、包摘要、内容索引、正式预测及实测索引和源码检查点。科学索引中的原服务器路径用于溯源。实际恢复使用内容索引中的交付相对路径。
- `cases/_replay/objects/` 按原文 SHA256 共享其余冻结依赖，索引记录实际 raw/gzip 编码。原文字节数和摘要均在恢复时核对。
- `reproduce.py` 调用 `sharelib.py` 恢复每个包，再由 `formal_cpu_worker.py` 执行该包指定的冻结 worker。需要单独导出输入时，可运行 `python -B cases/_replay/materialize.py --case 001_add_s1_d1 --work-dir ../c500_inputs`。
- 交付根目录中的 `TileSight_c500_20261030/` 可直接浏览和修改。源码仅在文件原文 SHA256 与该 case 的冻结条目相同时用于重建 `code/ts/`。其余条目从冻结依赖恢复，worker 始终从各自恢复后的包导入 TS。
- `DELIVERY_MANIFEST.json.gz` 列出交付文件的路径、字节数及 SHA256（清单自身除外）。`acceptance/REPLAY_ACCEPTANCE.json` 保存本次独立全量重放结果。

## Reduction R7 正式预测

79 项已并入现有的 `formal_current378`。单项示例和全量模式共用同一入口。未收敛的 `079_log_softmax_s1_d2` 通过同一入口重放其原正式预测。对已发布的 79 项，`materialize.py` 恢复的包内包含 `frozen_candidate/recipe/`、`frozen_candidate/inputs/`、`frozen_candidate/official/` 和冻结 CPU 运行时。

```bash
python -B cases/_replay/reproduce.py --case 061_reduce_sum_s1_d1 --work-dir ../reduction_replay
python -B cases/_replay/reproduce.py --all --work-dir ../current378_replay
```
