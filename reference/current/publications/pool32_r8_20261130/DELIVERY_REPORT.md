# Pool32 R8 正式校准与交付验收

正式索引 `c98112fb354ca2ef347d5d3761ff6957f61f79c8bb47f8e5b402fe5675f02d00` → `37250a62369a7b35ecbea9dc8bdea7abfcb8849b3706b70d36593a1e16a36f5b`。八个 Pool 算子共 32 项，每个核心 launch 的 kernel body 沿用各自正式基线，只在 total_s 计入一份 2.5590829749474158 µs，host_dispatch_s 为零。该项来自历史独立最小写探针 P50 2.560 µs 扣除已计写服务。本轮通过 CPU 预测和重放，沿用正式绑定的核心 MCPTI P50。

| 指标 | 发布前 | 发布后 |
|---|---:|---:|
| Pool32 MAPE | 19.352648% | 17.683692% |
| Pool32 APE 几何均值 | 14.555540% | 10.154828% |
| 全 378 项 MAPE | 27.579753% | 27.438465% |

改善 19，退化 11，持平 2。30 项按同一规则发布。148 s1 两项原已采用 R8，旧索引行和实体继续使用。逐项数据见 [COMPARISON32.csv](COMPARISON32.csv)。148 s2 两项 APE 分别增至 51.03% 和 47.68%。

32 项均完成冻结 TS 的官方分析、外置重放及适配 TS 的独立进程重算；每项完整 AnalysisResult、prediction、Perfetto 在三组计算间字节一致。封存后从正式入口再复核，并以每个 current 的 Program、配置和读取器在临时目录重新运行适配 TS。交付复验实际导入路径、逐个完整 AnalysisResult 哈希及计分字段见 [DELIVERY32.json](DELIVERY32.json)。独立复算的 worker 参数依次是输入目录、TS 库根目录和新建输出目录。每项正式计分字段为 core_launch.total_s。复算不需要采样原探针。

旧包实体按 [MIGRATION_MAP.json](MIGRATION_MAP.json) 进入各 case/history；30 个新候选实体移入 current/frozen_candidate。迁移后复查 7731 个旧对象和 7140 个新对象。348 条其余索引记录及 378 项正式实测绑定通过核对。[发布回执](POST_VERIFICATION.json)。前两次事务分别因共享代码目录重复建链接、旧包外部相对链接解析失败而回滚。最终版本复用代码目录链接，并在相关历史目录补足 _version_anchors 的兼容路径，保留原链接字节。
