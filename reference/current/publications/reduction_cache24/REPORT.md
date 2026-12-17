# Reduction第二批24项正式current无损发布

**全部24项新候选已实体迁入prediction_current，旧24项current完整实体迁入history。12目标＋12对照全部发布，包含4改善、6退化、14不变；其余354项保持。**

正式全378 MAPE **39.367772% → 39.347712%**；Reduction80 MAPE **51.509984% → 51.415202%**。median APE 34.577651%，APE≤20% 128/378，APE>100% 3/378。

GEMM12 MAPE 33.240014%、Normalization40 MAPE 42.955345%保持。正式测量仍为相同协作者MCPTI-backed Kineto排L2 P50汇总，本地新raw0；没有新预测或实测。

| 发布范围 | 原MAPE | 当前MAPE | 改善/退化/不变 |
| --- | ---: | ---: | ---: |
| 12目标（s1两dtype） | 75.331443% | 71.385473% | 4/0/8 |
| 12对照（s2两dtype） | 44.135711% | 47.449797% | 0/6/6 |
| 24整体 | 59.733577% | 59.417635% | 4/6/14 |

新正式索引SHA `882d3fec98f200115097b9baa8cd0083e3bf735e656cf4b69b6e456764a4f29d`。旧c400640e…全局索引原对象在 `/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_reduction_cache24_publish_20261114_54ec9a72/current_prediction_index.json`；根current_prediction_report.md指向本事务PREDICTIONS378.md。

24旧完整实体同盘renameat2 NOREPLACE迁至各case/history/before_publish_reduction_cache24_publish_20261114_54ec9a72/prediction_current；24新实体从已冻结runs迁入current，首Prod s1_d1采用已验收predict_r02，其余predict_r01。旧anchor/registry及case根报告原对象previous_routing保存，旧规范版本指固定history，新成功run经固定新版本anchor兼容。原未成功的首r01和其他控制/失败现场保留。

补充核对修正了8项Softmax/LogSoftmax继承的旧native_value_audit_sha256：旧审核哈希和路径显式保留为previous_native_value_audit的history引用，当前本地独立evidence_audit另以新字段绑定；不伪称新包包含旧审核文件。首次已提交索引8d18b7c4…及原commit/post回执的原对象均留在routing_checkpoint_r01，派生字段修订经锁和EXCHANGE再提交，OPTIONAL_AUDIT_ROUTING_*有完整回执。没有改动任何case科学文件或预测数值。

新旧所有Program/完整IR/billing/Options/Context/源码/预测/分析/Perfetto/原comparison整目录及input-output-archive冻结原字节、原对象保持；只新增独立发布与测量绑定元数据，未覆盖或重签原科学清单。新current_comparison/comparison_current与全局索引统一，measurement_current仍指相同正式测量freeze。原model_support与报告“未发布”文字保留为冻结阶段事实，正式状态看新publication_report。

后验独立核验：旧完整树6302、新原始完整树7912对象的SHA/inode/device/mode/mtime/nlink/链接保持；原候选14748交付成员按原run固定别名全量匹配，原24032保护对象按明确迁移映射保持。原Normalization发布9348成员亦按本次映射匹配，包含已发布GEMM保护关系；120对既有完整科学JSON重放SHA再核一致，没有新重放。

全部378当前及24旧history测量绑定核验通过，354未改索引字典/current根inode及7项关键科学/冻结文件保持。512组成对journal、pending0；6项迁移fixture及1项索引原子交换fixture通过。全局索引最后EXCHANGE原子提交，旧索引与全局报告路由原对象完整归档。新根仅因增加发布元数据发生mtime/nlink变化，原成员保持。

原缓存证据继续保留：74global站点均由官方cache_model/explicit_trace进入最终cost_groups，无对应全DDR覆盖；完整IR、数学/依赖/carry/同步/逻辑字节和架构数值不变。Prod及统计s1无可虚构的重复global，Softmax s2缓存命中但shared/ldst代理主导完成时间，统计s2原低估导致6项误差回退；不按APE舍弃或补回成本。全行坐标证明/FULL_COORDINATE_AUDIT24和SUPPLEMENTAL_GATE_FREEZE仍是后续复用该通道必须保留的审核依赖。

12目标仍11项APE>50%，准确性未收敛。cache率为tile-atomic/SDCM/cold/继承静态调度模型估计，非实测命中率；native/packing/依赖/SMEM端口/资源/发射重叠的物理因果未因此认证。原measurement新raw0、original-only/aux不计价、No133/Pow/Grouped及FAIL_NOT_CERTIFIABLE/nonblind限制保持。

CONTINUATION_INPUTS378、MIGRATION_MAP、DEPENDENCY_PROTECTION为最新正式续作入口；使用current本地selection/artifact_locations/cache_plan及固定registry，不追已裁剪过渡physical_path。保护全部新旧包、Normalization/GEMM结果、源码tar/runtime/外置重放、原MCPTI/cache/804 source_freeze.original及d728实际共享TS。

载荷复制 **0**、删除 **0**；新analyze/预测/重放/GPU/JIT/编译/实测/数值调参 **0**。本次只发布已有结果，完成后停止，不自动校准、精简或上传。

| case | 范围 | 原预测μs | 当前预测μs | 正式P50μs | 原APE | 当前APE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [063_reduce_prod_s1_d1](/data/c500/c500_learning/run/150Test_TS_predict_20261030/063_reduce_prod/063_reduce_prod_s1_d1/prediction_current/publication_report.md) | 目标 | 22.841096130 | 22.841096130 | 14.336000 | 59.326842% | 59.326842% |
| [063_reduce_prod_s1_d2](/data/c500/c500_learning/run/150Test_TS_predict_20261030/063_reduce_prod/063_reduce_prod_s1_d2/prediction_current/publication_report.md) | 目标 | 22.841096130 | 22.841096130 | 14.336000 | 59.326842% | 59.326842% |
| [063_reduce_prod_s2_d1](/data/c500/c500_learning/run/150Test_TS_predict_20261030/063_reduce_prod/063_reduce_prod_s2_d1/prediction_current/publication_report.md) | 对照 | 5.516066023 | 5.516066023 | 16.128000 | 65.798202% | 65.798202% |
| [063_reduce_prod_s2_d2](/data/c500/c500_learning/run/150Test_TS_predict_20261030/063_reduce_prod/063_reduce_prod_s2_d2/prediction_current/publication_report.md) | 对照 | 5.516066023 | 5.516066023 | 16.384000 | 66.332605% | 66.332605% |
| [072_reduce_var_s1_d1](/data/c500/c500_learning/run/150Test_TS_predict_20261030/072_reduce_var/072_reduce_var_s1_d1/prediction_current/publication_report.md) | 目标 | 31.231139973 | 31.231139973 | 16.128000 | 93.645461% | 93.645461% |
| [072_reduce_var_s1_d2](/data/c500/c500_learning/run/150Test_TS_predict_20261030/072_reduce_var/072_reduce_var_s1_d2/prediction_current/publication_report.md) | 目标 | 29.948014958 | 29.948014958 | 16.384000 | 82.788177% | 82.788177% |
| [072_reduce_var_s2_d1](/data/c500/c500_learning/run/150Test_TS_predict_20261030/072_reduce_var/072_reduce_var_s2_d1/prediction_current/publication_report.md) | 对照 | 13.474485991 | 11.972855569 | 22.528000 | 40.187829% | 46.853447% |
| [072_reduce_var_s2_d2](/data/c500/c500_learning/run/150Test_TS_predict_20261030/072_reduce_var/072_reduce_var_s2_d2/prediction_current/publication_report.md) | 对照 | 13.474485991 | 11.972855569 | 22.784000 | 40.859875% | 47.450599% |
| [073_reduce_std_s1_d1](/data/c500/c500_learning/run/150Test_TS_predict_20261030/073_reduce_std/073_reduce_std_s1_d1/prediction_current/publication_report.md) | 目标 | 31.236465443 | 31.236465443 | 16.896000 | 84.874914% | 84.874914% |
| [073_reduce_std_s1_d2](/data/c500/c500_learning/run/150Test_TS_predict_20261030/073_reduce_std/073_reduce_std_s1_d2/prediction_current/publication_report.md) | 目标 | 29.953340428 | 29.953340428 | 16.896000 | 77.280661% | 77.280661% |
| [073_reduce_std_s2_d1](/data/c500/c500_learning/run/150Test_TS_predict_20261030/073_reduce_std/073_reduce_std_s2_d1/prediction_current/publication_report.md) | 对照 | 13.474752265 | 11.973121842 | 22.528000 | 40.186647% | 46.852265% |
| [073_reduce_std_s2_d2](/data/c500/c500_learning/run/150Test_TS_predict_20261030/073_reduce_std/073_reduce_std_s2_d2/prediction_current/publication_report.md) | 对照 | 13.474752265 | 11.973121842 | 22.784000 | 40.858707% | 47.449430% |
| [078_softmax_s1_d1](/data/c500/c500_learning/run/150Test_TS_predict_20261030/078_softmax/078_softmax_s1_d1/prediction_current/publication_report.md) | 目标 | 45.480853395 | 42.430666599 | 27.904000 | 62.990444% | 52.059442% |
| [078_softmax_s1_d2](/data/c500/c500_learning/run/150Test_TS_predict_20261030/078_softmax/078_softmax_s1_d2/prediction_current/publication_report.md) | 目标 | 45.962025275 | 42.911838480 | 29.952000 | 53.452275% | 43.268692% |
| [078_softmax_s2_d1](/data/c500/c500_learning/run/150Test_TS_predict_20261030/078_softmax/078_softmax_s2_d1/prediction_current/publication_report.md) | 对照 | 77.617970113 | 77.617970113 | 127.232000 | 38.994930% | 38.994930% |
| [078_softmax_s2_d2](/data/c500/c500_learning/run/150Test_TS_predict_20261030/078_softmax/078_softmax_s2_d2/prediction_current/publication_report.md) | 对照 | 78.820899815 | 78.820899815 | 122.368000 | 35.587000% | 35.587000% |
| [079_log_softmax_s1_d1](/data/c500/c500_learning/run/150Test_TS_predict_20261030/079_log_softmax/079_log_softmax_s1_d1/prediction_current/publication_report.md) | 目标 | 41.230501784 | 38.180314988 | 22.272000 | 85.122583% | 71.427420% |
| [079_log_softmax_s1_d2](/data/c500/c500_learning/run/150Test_TS_predict_20261030/079_log_softmax/079_log_softmax_s1_d2/prediction_current/publication_report.md) | 目标 | 41.711673664 | 38.661486868 | 24.320000 | 71.511816% | 58.969930% |
| [079_log_softmax_s2_d1](/data/c500/c500_learning/run/150Test_TS_predict_20261030/079_log_softmax/079_log_softmax_s2_d1/prediction_current/publication_report.md) | 对照 | 64.874934811 | 64.874934811 | 112.384000 | 42.273869% | 42.273869% |
| [079_log_softmax_s2_d2](/data/c500/c500_learning/run/150Test_TS_predict_20261030/079_log_softmax/079_log_softmax_s2_d2/prediction_current/publication_report.md) | 对照 | 66.077864512 | 66.077864512 | 105.728000 | 37.502020% | 37.502020% |
| [084_mean_var_welford_s1_d1](/data/c500/c500_learning/run/150Test_TS_predict_20261030/084_mean_var_welford/084_mean_var_welford_s1_d1/prediction_current/publication_report.md) | 目标 | 31.234071034 | 31.234071034 | 16.128000 | 93.663635% | 93.663635% |
| [084_mean_var_welford_s1_d2](/data/c500/c500_learning/run/150Test_TS_predict_20261030/084_mean_var_welford/084_mean_var_welford_s1_d2/prediction_current/publication_report.md) | 目标 | 29.950946019 | 29.950946019 | 16.640000 | 79.993666% | 79.993666% |
| [084_mean_var_welford_s2_d1](/data/c500/c500_learning/run/150Test_TS_predict_20261030/084_mean_var_welford/084_mean_var_welford_s2_d1/prediction_current/publication_report.md) | 对照 | 13.474582202 | 11.972951780 | 22.528000 | 40.187401% | 46.853019% |
| [084_mean_var_welford_s2_d2](/data/c500/c500_learning/run/150Test_TS_predict_20261030/084_mean_var_welford/084_mean_var_welford_s2_d2/prediction_current/publication_report.md) | 对照 | 13.474582202 | 11.972951780 | 22.784000 | 40.859453% | 47.450177% |

交付双遍核验见DELIVERY_VERIFICATION；MEMORY.final为封存前合并快照，根MEMORY另存带外完成回执。
