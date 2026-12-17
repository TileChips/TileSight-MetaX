# Normalization12正式current无损迁移发布

**12项有据Program修正已全部实体发布current，旧12包完整实体迁入history。包括8改善、3退化、1延迟不变，不按APE择优；其余16项未改Program对照仍保留原current和候选。**

正式全378 MAPE **42.655005% → 42.594728%**，median APE 32.519360%，APE≤20% 122/378。Normalization40 MAPE **65.570636% → 65.001021%**，原21项仍全部>50%、11项>100%，准确性未收敛。

新正式索引SHA：`af598207902987127d57262ae3c30f9bc8da63425775320db067665f675b220b`。旧2d3eaf5c…全局索引原对象在`/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_normalization12_20261108_7d48ffd1/current_prediction_index.json`。用户授权对象是本对话Normalization修正；独立前端和成本规则不再修改，不重跑科学分析/预测/比较。

准备时先读到be0a929e，随后另一分支完成Reduction12发布2d3eaf5c；在本轮任何产品写入前重新固定最新基线、核对Normalization原包未变、确认上一事务提交及锁空闲。本轮保留EW17及native Reduction12等全部366个其他case更新，不从旧43.194540%基线覆盖发布。

全部旧12实体同盘NOREPLACE rename至各case/history/before_publish_normalization12_20261108_7d48ffd1/prediction_current；新12实体从各case/runs/normalization_native28_20261107_644ff6c2/attempts/predict_r01迁入prediction_current。旧anchor/registry及root report原对象完整在previous_routing，旧规范版本anchor固定history；新原run通过固定新anchor兼容，未来改版须先同步retarget。原始路由快照只作证据，不能作为当前科学版本入口。

原Program、完整IR、计费视图、配置/成本政策、AnalysisResult/prediction/Perfetto、原comparison整目录、input/output/archive freezes及全部原成员保持原字节和对象。只添加新发布说明、model_support/Program变化摘要、只读verify_publication与新的发布冻结；BN政策/1→/2仅采用原冻结标签/能力，官方数值成本未变。

POST_VERIFICATION：旧12完整树1696对象、新12原始完整树4012对象逐inode/SHA/mode/mtime/硬链接/链接目标保持；原候选22587交付成员通过固定源路径全量匹配；1140原编译/科学hash按精确迁移映射匹配。旧/新发布和原archive只读verifier通过，既有60对科学JSON重放SHA一致；未重新运行重放。

其余366项索引字典/current实体/package-publication锚点保持，包括16个未改Program对照。前次Reduction12发布294交付对象按外部映射核验，旧manifest不改/不重签。journal 206组成对intent/done、pending0，全局索引最后原子交换提交，旧索引原对象完整归档。

载荷复制 **0**、删除 **0**；新预测/实测/分析/重放/数值调参 **0**。6项迁移fixture＋1项索引交换fixture本轮通过。新候选根仅因增加发布元数据改变mtime/nlink，其原内部目录、所有原文件对象保持。

CONTINUATION_INPUTS378、MIGRATION_MAP、DEPENDENCY_PROTECTION和CURRENT_CATEGORY_SUMMARY是新正式续作入口。保护单份Normalization源码tar/runtime、外置执行与重放闭包、16对照候选、所有history、原MCPTI/cache/804份source_freeze.original、原d728实际共享TS；本发布不授权精简。strict_blind仍FAIL_NOT_CERTIFIABLE/nonblind_engineering_candidate，No133/core-only、Pow动态次数和停止边界等保持。

| case | current预测 μs | 原MCPTI P50 μs | 原APE | current APE | 结果 |
|---|---:|---:|---:|---:|---|
| 092_fused_add_layer_norm_s1_d1 | 110.260557 | 52.352000 | 113.064797% | 110.613840% | improved |
| 092_fused_add_layer_norm_s1_d2 | 114.109933 | 52.224000 | 120.957907% | 118.500943% | improved |
| 092_fused_add_layer_norm_s2_d1 | 215.013991 | 113.408000 | 91.856166% | 89.593319% | improved |
| 092_fused_add_layer_norm_s2_d2 | 222.712741 | 103.040000 | 118.632561% | 116.142024% | improved |
| 093_batch_norm_fwd_s1_d1 | 3.765132 | 9.472000 | 60.249869% | 60.249869% | unchanged |
| 093_batch_norm_fwd_s1_d2 | 4.021757 | 9.984000 | 62.288337% | 59.717974% | improved |
| 093_batch_norm_fwd_s2_d1 | 5.694976 | 6.144000 | 7.047284% | 7.308336% | regressed |
| 093_batch_norm_fwd_s2_d2 | 5.951601 | 6.656000 | 14.197493% | 10.582920% | improved |
| 094_batch_norm_bwd_s1_d1 | 5.852986 | 12.032000 | 51.321515% | 51.354841% | regressed |
| 094_batch_norm_bwd_s1_d2 | 6.366236 | 14.848000 | 60.553641% | 57.123952% | improved |
| 094_batch_norm_bwd_s2_d1 | 8.416323 | 12.032000 | 29.983852% | 30.050504% | regressed |
| 094_batch_norm_bwd_s2_d2 | 8.929573 | 13.056000 | 35.475315% | 31.605596% | improved |

原校准科学入口仍为Normalization campaign REPORT/FINAL_ACCEPTANCE/RESIDUAL_ANALYSIS21；其中43.194540→43.134264%仅是当时旧全局基线的候选比较，不替代本次基于2d3…最新全局发布统计。

最终二遍交付回执见DELIVERY_VERIFICATION；MEMORY.final为封存前合并快照，根MEMORY另存带外最终回执。
