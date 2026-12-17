# 120 W4独立读取服务预算两项：已正式发布

按用户明确要求，将最新两个W4_K1_DISJOINT候选全部发布current，包含APE退化的s2。两个旧prediction_current完整实体迁入各case/history/before_publish_w4_disjoint_publish_20261117_dacb5eee/prediction_current；两个新候选实体迁入prediction_current。原成功run保留固定版本兼容链接；旧anchor/registry/根报告原对象完整归档，旧版本活动anchor固定history。全程同盘renameat2 NOREPLACE，最后原子EXCHANGE全局索引并保存旧索引原对象。主体复制0、删除0；没有新预测、重放、GPU、实测或模型/架构/默认修改。

| case | 当前预测µs | 原current APE → 当前APE |
|---|---:|---:|
| 120_gemm_w4a16_s1_d1 | 7.161466728 | 55.396608% → 33.211807% |
| 120_gemm_w4a16_s2_d1 | 12.632857421 | 41.435342% → 49.536665% |

正式P50仍5.376/8.448µs。W4两项MAPE48.415975148%→41.374235620%，s1改善、s2退化，两个均由低估变高估。原长流式预算候选未发布，不按APE混用预算。GEMM12正式MAPE 16.834476444%→15.660853189%；全378正式MAPE 38.826901340%→38.789643459%。其余376项索引字典/current根对象和七个科学/冻结文件保持，包含此前已发布114两项。

预算来源为/data/c500/c500_learning/run/c500_w4_disjoint_service_20261117_e43b2425。每CTA128thread、单K独立读取activation4096B+packed2048B+scale128B+zero32B，总6304B；s1为8CTA/request=unique50432B，s2为64CTA/request=unique403456B，冷态驱逐/热态预热在计时外、目标单遍。s1总DDR/L2预算14.071428571/16.416666667GB/s，s2为98.5/121.230769231GB/s。Context.max_util=选定总Bps/原arch，再由oracle除active_AP×residency，无提前分摊。目标Program/IR/TileAccess/真实地址/cache/数学/解码/MMA/loops/barrier/资源及其他成本保持，复用只由TS缓存模型计算。热态作L2仍既定假设；沿用读写共享预算，未独立标定C写；原三级流水仍是模型假设，误差尚未收敛。

694个旧包对象及644个新包原对象均通过SHA/inode/dev/mode/mtime/nlink/链接核验。所有科学JSON、原manifest及input/output/archive冻结保留原字节，附加publication metadata单列。原候选交付1237文件仍可经原run兼容链接核验。378当前与2历史实测绑定通过，46对journal闭合/pending0，6迁移fixture和1原子索引fixture通过；2186个其他原对象未变。

新正式索引SHA：`a3d52e7edbb70ddb617a14f3690dd9b37ff52d84d938718ab3a0bd02139356a2`。

旧索引原对象：`/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_w4_disjoint_publish_20261117_dacb5eee/current_prediction_index.json`。MIGRATION_MAP/HISTORY_COMPARISON_ROUTING_VIEWS解释历史JSON的旧物理路径，不改写科学文件或旧索引；原报告/冻结中的“未发布”属于原实验阶段，以publication_report/正式索引判断现在状态。

后续入口：本事务CONTINUATION_INPUTS378.json、MIGRATION_MAP.json、DEPENDENCY_PROTECTION.json及各current本地selection/artifact_locations/版本registry。所有history、微基准源/原样本/冻结、cache、原MCPTI、804份原source_freeze及d728真实共享TS保持。MEMORY已更新；本轮完成停止，不继续校准、删除或运行GPU。
