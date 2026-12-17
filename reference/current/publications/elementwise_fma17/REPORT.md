# Elementwise17正式current无损迁移发布

用户授权的全部17项已实体发布；原current入口全部归档history。包括6项退化结果，没有按APE筛选。

正式全378 MAPE **42.459407%**，median APE 32.518694%，APE≤20% 127/378。Elementwise192 MAPE **27.824614%**，APE>100%为0。

当前索引SHA：`be0a929e7b553997483dc568488945c505e08be6361c8317b481603b2d260bac`。旧6b3042cb…全局索引原对象保留于`/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_fma17_20261107_5f2a9c81/current_prediction_index.json`；旧科学JSON和历史manifest没有改写或重签。

旧17入口的实际情况：9个旧实体包同盘rename到各case/history/before_publish_fma17_20261107_5f2a9c81/prediction_current；8个旧入口原为指向history的绝对链接，其原链接对象整体归档，原历史实体与旧固定版本路由留在原位置。没有复制出第二份旧包。

17新包从各case/runs/compiled_fma17_20261107_9ea14c62/attempts/predict_r01同盘NOREPLACE迁入prediction_current；原run通过固定新版本anchor兼容。9组旧anchor/registry和17份旧根报告原对象移入previous_routing；8组已固定history的旧路由保持不变。归档的原始路由快照仅作原字节证据，规范旧版本入口始终指向相应history。

只增加新发布元数据、只读verify_publication、比较入口和版本位置；原Program/配置/IR/AnalysisResult/prediction/Perfetto/input-output-archive freeze及其余所有原成员不变。新比较目录只提供原comparison.json的相对链接与发布冻结，不重新比较或重写比较结果。原model_support.json也未覆盖。

独立POST_VERIFICATION：旧17完整树2465对象、新17原始完整树5729对象的inode/SHA/mode/mtime/硬链接与链接目标保持；根目录仅因新增发布元数据改变mtime/nlink。旧/新发布及原archive只读verifier全部通过，既有85对重放SHA再核一致，没有重跑重放。

原FMA候选交付14423成员在原路径逐项匹配，原manifest不改；361个未涉及case的索引字典、current对象及package/publication冻结保持；378个current现均为实体目录。journal 242组成对intent/done、pending0。全局索引最后通过原子交换提交，旧索引原对象随后归档，current索引路径没有空窗。

预测载荷复制 **0**、删除 **0**；新预测/实测/分析/重放/数值调参 **0**。7项迁移/索引安全检查通过；首轮测试缺少替代current上下文导致的fixture失败现场保留，未触碰实际包。

CONTINUATION_INPUTS378、MIGRATION_MAP、DEPENDENCY_PROTECTION为新续作入口；使用current本地selection/artifact_locations和固定版本源码，不追已裁剪过渡路径。保护原候选campaign SOURCE_PACKAGE.tar.gz/runtime_shared、各历史版本、原MCPTI与缓存、全部source_freeze.original以及实际共享TS目标d728cf31/shared/ts。此发布不授权任何精简。

其他Reduction12和Normalization28候选未发布，Pow参数层/设备恢复停止边界保持。所有case继续对齐原旧卡MCPTI核心P50，FP8两项排除；严格盲测仍FAIL_NOT_CERTIFIABLE，不将物理成本或误差校准声明为完成。

| case | current预测 μs | 原MCPTI P50 μs | APE | 旧入口归档方式 |
| --- | ---: | ---: | ---: | --- |
| 026_erf_s1_d1 | 108.875885 | 76.032000 | 43.197449% | 原history链接归档，历史实体保留 |
| 026_erf_s1_d2 | 108.242342 | 69.888000 | 54.879724% | 原history链接归档，历史实体保留 |
| 026_erf_s2_d1 | 1737.190538 | 1171.968000 | 48.228496% | 原history链接归档，历史实体保留 |
| 026_erf_s2_d2 | 1727.081919 | 1060.608000 | 62.838855% | 原history链接归档，历史实体保留 |
| 038_gelu_s1_d1 | 207.895379 | 123.648000 | 68.134850% | 原history链接归档，历史实体保留 |
| 038_gelu_s1_d2 | 215.642247 | 136.960000 | 57.449070% | 原history链接归档，历史实体保留 |
| 038_gelu_s2_d1 | 0.278676 | 2.816000 | 90.103830% | 原history链接归档，历史实体保留 |
| 038_gelu_s2_d2 | 0.292710 | 2.688000 | 89.110479% | 原history链接归档，历史实体保留 |
| 039_gelu_tanh_s1_d1 | 212.322161 | 151.808000 | 39.862300% | 旧实体完整迁入history |
| 039_gelu_tanh_s1_d2 | 220.069028 | 166.400000 | 32.253022% | 旧实体完整迁入history |
| 039_gelu_tanh_s2_d1 | 0.286696 | 2.816000 | 89.819045% | 旧实体完整迁入history |
| 039_gelu_tanh_s2_d2 | 0.300730 | 2.816000 | 89.320672% | 旧实体完整迁入history |
| 048_geglu_s1_d1 | 285.151343 | 226.816000 | 25.719236% | 旧实体完整迁入history |
| 048_geglu_s1_d2 | 343.072850 | 260.096000 | 31.902394% | 旧实体完整迁入history |
| 048_geglu_s2_d1 | 0.212128 | 2.560000 | 91.713750% | 旧实体完整迁入history |
| 048_geglu_s2_d2 | 0.264641 | 2.560000 | 89.662473% | 旧实体完整迁入history |
| 051_lerp_s1_d1 | 40.257287 | 37.888000 | 6.253396% | 旧实体完整迁入history |

最终交付回执见DELIVERY_VERIFICATION；封存前MEMORY快照与根MEMORY带外完成记录分开，不倒改任何历史科学清单。
