# 114小shape独立读取服务预算两项：已正式发布

用户授权发布上一轮纠正后的两项AB_K1_DISJOINT_384KiB结果。两个旧prediction_current完整实体迁入各case/history/before_publish_bmm16_disjoint_publish_20261117_72e06d9b/prediction_current，两个新候选包实体迁入prediction_current。全程同盘renameat2 NOREPLACE，最后原子EXCHANGE全局索引；原索引原对象也完整归档。主体复制0、删除0；没有新预测、重放、GPU、实测或模型/架构/默认修改。

| case | 当前预测µs | 原current APE → 当前APE |
|---|---:|---:|
| 114_batched_gemm_s1_d1 | 17.131726556 | 72.995440% → 7.936785% |
| 114_batched_gemm_s1_d2 | 17.741210938 | 68.649794% → 13.609189% |

这次替换的原正式current预测为4.286163723/4.895648105µs，不是尚未发布的长流式预算V1候选。正式P50仍15.872/15.616µs；两项当前MAPE10.772987077%。GEMM12正式MAPE 26.842748153% → 16.834476444%，全378正式MAPE 39.144624251% → 38.826901340%。其余376项索引内容、current根对象及七个科学/冻结文件保持。

预算来源为c500_bmm16_disjoint_service_20261117_f63c9a72：16CTA×256线程，每CTA单步独立A8KiB+B16KiB，全部请求量=唯一读取量384KiB；计时外驱逐、计时内单遍。DDR总预算90.352941176GB/s、热态/L2总预算109.714285714GB/s，通过已有Context.max_util=选定总Bps/原arch，由oracle再除active_AP×residency，无提前分摊。目标Program/IR/真实地址/TileAccess/cache报告/数学/循环/barrier/资源保持，跨CTA复用仍只由TS缓存模型计算。L2热态采用既定建模假设；沿用读写共享预算，未独立标定C写。既有三级流水仍为模型假设，不是硬件执行见证。

694个旧包对象和644个新包原对象均通过SHA/inode/dev/mode/mtime/nlink/链接检查，科学JSON、原manifest及input/output/archive冻结原字节保持。原候选交付1204文件仍可经原run兼容链接全量核验，7只读外部依赖预核匹配；378当前及2历史正式实测绑定通过。46对迁移journal闭合、pending0；6迁移fixture及1原子索引fixture通过。1530个其他原保护对象保持。

新正式索引SHA：`33198346110ed2b653ead8201059fa0ce5cba73e0ad02222ba36118368e7a566`。

旧索引完整实体：`/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_bmm16_disjoint_publish_20261117_72e06d9b/current_prediction_index.json`。原版本anchor固定history，新版本anchor固定本次current；旧anchor/registry/根报告原对象归档previous_routing，原成功run保留兼容链接。历史索引/科学JSON的旧物理路径由MIGRATION_MAP/HISTORY_COMPARISON_ROUTING_VIEWS解释，不改写历史。原archive/report中的未发布状态属于原冻结阶段，以当前publication_report/索引判断现在状态。

后续入口为本事务CONTINUATION_INPUTS378.json、MIGRATION_MAP.json、DEPENDENCY_PROTECTION.json及current本地selection/artifact_locations/固定registry。全部历史、微基准源码/原样本/冻结、缓存、原MCPTI、804原source_freeze及d728实际共享TS继续保留；不恢复已终止实验。本轮完成停止，不继续校准、删除或运行GPU。
