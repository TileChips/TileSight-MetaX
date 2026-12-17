# Normalization40 R7 正式入口与 13 个已撤回专项包清理

40 项 R7 均已在各 case 的 prediction_current。按 2026-12-09 的用户指令永久删除上次回退迁入 history 的 13 个实体旧包。共删除 460 个普通文件、208 个包内链接和 162 个目录，普通文件共 43,234,195 字节（41.23 MiB）。这些树在删除前占用 43.27 MiB 分配块，另有 26 个仅指向它们的旧版本和 runs 链接同步退役。

| 发布后复核 | 结果 |
| --- | --- |
| 40 项 current 包实体、文件、哈希及链接核对 | 40/40 相同 |
| 删除后从 case 冻结输入运行交付库 TS.analyze | 40/40 独立 CPU 进程通过 |
| AnalysisResult、原生预测 JSON、Perfetto | 120/120 对逐字节相同 |
| 全部正式预测与 MCPTI 核心 P50 绑定 | 378/378 保持 |
| Normalization40 MAPE / APE 几何平均 | 26.614574% / 17.028523% |
| 全量 378 项 MAPE / APE 几何平均 | 21.037741% / 12.288071% |

新索引 SHA256 为 05a9190034add4b323aed558e5f1c4fb08c874b32a1cf5060a994c90f0101d68。此次调整 13 项的历史位置和清理收据。每项的 history 指向最近仍保留的同 case 历史包，原预测版本标识、正式入口、预测值及实测绑定继续沿用 R7 发布。其余 365 行原样保留。原索引 SHA256 为 a3bb37314c05a99d86167bbeb653efb932a35a7abaeefdc2ceb7ce1a10bae934，完整原文件在 [INDEX_BEFORE.json](INDEX_BEFORE.json)。

原先 13 个目录和临时隔离位置均已核对为空缺，每个原目录的父目录保留 ROLLBACK_REASON.json 和 PACKAGE_RETIREMENT.json。前者解释撤回原因“待复核”，后者记录本次永久删除。原版本登记已标记退役。曾要求完整读取这些 13 个旧包的历史核验只能结合本次精确删除清单解释。旧清单及科学记录保持原字节。

逐项路径和旧版本入口见 [DELETE_PLAN.json](DELETE_PLAN.json)，每个删除对象的名称、身份及内容摘要见 [OLD_OBJECTS13.json](OLD_OBJECTS13.json)。[删除凭证](PURGE_COMPLETE.json) · [重新预测的 40 项哈希与隔离证明](REPLAY40.json) · [验收汇总](ACCEPTANCE.json)。

本次正式索引的只读核验命令为 `.venvs/c500-20261025/bin/python -B run/c500_norm13_special_retire_20261209_p31bntFA/verify_current.py`。
