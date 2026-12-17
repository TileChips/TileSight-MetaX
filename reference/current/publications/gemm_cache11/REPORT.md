# 11项GEMM最新缓存候选已正式发布

按用户弹窗明确确认的全部11项执行：9项Dense/BMM/W4缓存候选，以及2项Grouped完整gate_cache候选，包含退化项；Grouped gate_only控制组仍保留原runs。没有按APE择优。

11个旧prediction_current已完整实体迁入各case/history/before_publish_gemm_cache11_20261112_80b667f7/prediction_current；11个新候选实体迁入各case/prediction_current。全程载荷复制0、删除0，原科学JSON、输入/输出/归档manifest原字节保持；没有新预测、重放、GPU、JIT、编译、实测、模型成本修改或远端同步。

| case | 原预测µs | 当前预测µs | 正式P50µs | 原APE | 当前APE |
|---|---:|---:|---:|---:|---:|
| 109_gemm_s1_d2 | 261.219322 | 175.530871 | 169.344000 | 54.253662% | 3.653434% |
| 109_gemm_s2_d2 | 10318.163205 | 7619.357920 | 6337.792000 | 62.803753% | 20.221016% |
| 120_gemm_w4a16_s1_d1 | 2.378680 | 2.378680 | 5.376000 | 55.753729% | 55.753729% |
| 120_gemm_w4a16_s2_d1 | 5.165764 | 4.876876 | 8.448000 | 38.852229% | 42.271830% |
| 109_gemm_s2_d1 | 10306.125888 | 7607.320604 | 6219.008000 | 65.719772% | 22.323699% |
| 114_batched_gemm_s1_d1 | 3.764535 | 3.670021 | 15.872000 | 76.281911% | 76.877390% |
| 114_batched_gemm_s1_d2 | 4.374019 | 4.279505 | 15.616000 | 71.990142% | 72.595383% |
| 114_batched_gemm_s2_d1 | 465.804229 | 319.395263 | 359.552000 | 29.551283% | 11.168548% |
| 114_batched_gemm_s2_d2 | 471.899073 | 325.490107 | 363.136000 | 29.951058% | 10.366885% |
| 117_grouped_gemm_s1_d1 | 3975.457091 | 1700.251494 | 2866.944000 | 38.665321% | 40.694639% |
| 117_grouped_gemm_s1_d2 | 3993.741623 | 1712.441182 | 2892.288000 | 38.082432% | 40.792854% |

当前全378 MAPE 40.259709004%（此前40.696708702%），median APE 34.577651464%，APE≤20% 127/378；GEMM12 MAPE 33.240013523%。11项5改善、5退化、1不变，Grouped完整缓存候选APE40.694639%/40.792854%，不能把本次发布当作其准确性校准成功。

正式索引SHA256：`bbaa49ee08091fe7dc8b6b0be2bb5f8702305b758f43641ee7706363d6949f35`。原fc5a56f1…索引原对象完整保存在`/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_gemm_cache11_20261112_80b667f7/current_prediction_index.json`；当前全局报告`/data/c500/c500_learning/run/150Test_TS_predict_20261030/current_prediction_report.md`已指向本事务PREDICTIONS378.md。历史Excel/CSV保持旧快照，本轮未额外更新。

## 无损证据

6个迁移fixture及1个原子索引fixture通过。采用同盘renameat2(NOREPLACE)移动原对象，不跨盘copy；EXCHANGE最后原子提交全局索引，再将旧索引原对象实体归档。11套旧anchor/registry/根case报告及旧全局报告路由原对象也完整history；重建的旧版本anchor固定history，新版本anchor固定current，原成功run路径保留兼容链接。

独立复验旧整树2649、新原始整树3635对象的SHA/inode/device/mode/mtime/nlink/链接目标全部保持。新包仅根部新增发布/路由元数据；根目录mtime/nlink因新增元数据允许变化，原所有成员不变，不冒称新根元数据也原封不动。原8027个候选交付成员在原路径经稳定版本链接核验匹配；两项gate_only及失败静态attempt亦保持。

11项新旧publication、原input/output/archive冻结均通过；378当前及11旧history的正式测量绑定通过。其余367项索引字典/current根inode及7个科学/冻结文件逐项一致；不是对其余367整树的全量重扫。235组成对journal操作、pending0。原科学证据未重签、未重标。

候选report.md/report.json/comparison/中未发布等文字是原阶段证据，保持字节不改。当前正式状态由publication_report、current_comparison和当前索引表达；新publication_manifest/package/publication冻结绑定新发布元数据，原科学冻结独立保留。新comparison_current与comparison_result统一指向current_comparison，measurement_current仍指向原正式排L2汇总，无新测量。

## 物理模型与测量限制

缓存率仍为tile-atomic/SDCM及声明调度下的模型估计，不能改称实测命中率。Grouped只支持已证明的原输入16组size256、1024活跃矩阵CTA与512前缀CTA，原IR条件保留；metadata512B lane-issued/4B唯一驻留字约定及source2warp/occupancy/overlap/最终ISA缺口保持。不因发布而获得域外shape支持或物理时序认证。

正式实测沿用用户接受的MCPTI-backed Kineto Activity P50协作者汇总，100样本/例为来源声明，本地新raw=0；原生历史MCPTI证据保留但不能当作本批新raw。非严格盲化、original-only、aux不计价、No133 core-only/Pow通用域等其他限制保持。

## 续作入口

- PLAN.json / MIGRATION_MAP.json：11项完整新旧路径、旧路由及原索引迁移。
- POST_VERIFICATION.json / inventory/：逐对象无损核验。
- CONTINUATION_INPUTS378.json：每case current本地selection/artifact_locations/版本registry。
- DEPENDENCY_PROTECTION.json：保留全部新旧包、源码归档、运行闭包、独立重放、gate_only、失败attempt、历史缓存与MCPTI，尤其d728cf31/shared/ts实际共享依赖。
- current/verify_archive.py验证原科学归档；current/verify_publication.py只读验证当前发布包；当前正式测量绑定可用既有measurement verifier核对。

本次发布不授权后续清理、继续校准/预测/实测、恢复M3或Pow/L2采样、更新GPU环境或上传。保存完成后停止。
