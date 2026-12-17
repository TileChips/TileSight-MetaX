# 109 GEMM四项整块三级流水假设：实际预测及正式发布完成

按用户要求以新整块DDR→L2→SMEM三级流水假设替换当前理想服务下界版，四项统一规则、保留全部改善和退化。先完成新科学实验统一输入冻结、4次官方CPU预测＋4次实际数据盘独立重放、20对完整科学JSON逐字节一致，再无损实体发布。没有GPU/JIT、编译、新实测或目标时延拟合。

| case | 原下界预测µs | 当前三级流水预测µs | 正式P50µs | 原下界APE | 当前APE |
|---|---:|---:|---:|---:|---:|
| 109_gemm_s1_d1 | 158.428303 | 167.743506 | 171.520000 | 7.632752% | 2.201781% |
| 109_gemm_s1_d2 | 158.733045 | 168.048248 | 169.344000 | 6.265917% | 0.765160% |
| 109_gemm_s2_d1 | 6257.917973 | 6925.178205 | 6219.008000 | 0.625662% | 11.355030% |
| 109_gemm_s2_d2 | 6269.955290 | 6937.215521 | 6337.792000 | 1.070352% | 9.457924% |

四109 MAPE3.898670996%→5.944973365%；s1两项改善，s2两项退化。新正式全378 MAPE39.282688202%（此前39.261034209%）、GEMM12 MAPE31.191762598%（此前30.509661809%）；median34.577651464%，≤20%130/378。没有按误差选择不同case使用不同规则。

## 新模型假设

显式`Sequence.execution_model='whole_tile_three_stage_pipeline'`，原serial与ideal_streaming_lower_bound模式保留。仅A/B区域使用两任务三阶段、每阶段A先B、整块完成前一级才进入下一级的闭式公式：

`T_pair=aDDR+max(aL2+aSMEM,aL2+bL2,bDDR+bL2)+bSMEM`

各case使用自身原有资源服务量，s1每轮388.245152517ns、s2每轮422.073104802ns，不统一硬编码388.245ns。原LDST为SMEM端口代理，仍保留资源需求但不重复增加第四级；独立LDST/未知资源或无法满足原completion的输入明确拒绝。原完整IR、leaf/work/bytes/count/FLOPs、全部cost_groups和cache报告、Options/Context/架构/循环/barrier/驻留及其他成本均原样，完整Program差异仅模型selector/region名及声明metadata。所有kernel差额由waves×112×(新pair−旧pair)独立闭合。

与原下界相比，新增的是单次搬运内部的整块阶段依赖，不是从编译信息发现了新事实。阶段划分、缓存命中流量解释和整块粒度仍是模型假设，不宣称已核实真实C500数据通路/分块调度或硬件witness。AnalysisResult/Program/预测/Perfetto及current发布元数据保留该标记，不画虚构的A/B硬件时序条。

## 无损迁移及正式入口

四旧current完整实体迁入各case/history/before_publish_gemm_three_stage4_publish_20261114_679585ed/prediction_current，四新包由各case/runs/gemm_three_stage4_20261114_cebb3dfe/attempts/predict_r01实体迁入prediction_current。旧版本anchor固定history、新版本anchor固定current，原新run保留固定版本兼容链接；原registry/anchor/根case报告及旧全局报告/索引原对象完整history。只同盘renameat2 NOREPLACE，最后EXCHANGE原子提交索引，载荷复制0、删除0。

最新正式索引SHA `c94ea4bc4c5c1add2e4d0fef4aee715c920a6ffa64303ed52652ec5dcaf03788`；旧0a0543索引原对象完整保存在`/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_gemm_three_stage4_publish_20261114_679585ed/current_prediction_index.json`。当前全局报告链接指本事务PREDICTIONS378.md；CONTINUATION_INPUTS378/MIGRATION_MAP/DEPENDENCY_PROTECTION是最新续作、路径和依赖入口。

独立复验旧完整树1391＋新原始完整树1324对象SHA/inode/device/mode/mtime/nlink/链接无损；新包根仅新增发布元数据。原2404科学交付成员及input/output/archive冻结保持；378 current与4旧history测量绑定通过；374未改索引字典/current根与7关键科学冻结保持。87对journal操作、pending0，6迁移fixture＋1索引fixture通过。已知更早report.json时间戳例外仍保留原记录，不修改、不扩展；本次四个旧下界包及四新包严格通过。

科学实验140项测试通过；发布后6项固定旧版本anchor静态回归通过，确认原下界版Program仍可读且配置保持。科学规则和源码在首analyze前冻结，之后未改；源码revision9276c0ab4749a9841d18e5c49fa47b6b2a0aa045f608e18f03e7f1dc9a3ab518、1544成员归档完整，完整结果及源码差异见`/data/c500/c500_learning/run/ts_c500_gemm_three_stage4_20261114_cebb3dfe`。原科学JSON/manifest及候选阶段报告字节不改，不重签；正式状态由新增publication_report/current_comparison和索引表达。发布阶段没有重跑预测或重放。

APE仍用用户接受的MCPTI-backed Kineto排L2 P50协作者汇总，100样本/例是来源声明，本地新raw=0，无新binary认证。非严格盲化、original-only、aux不计价与既有No133/Pow/Grouped边界保持。保留所有新旧current/history、原科学冻结/MCPTI/cache、源码/runtime/实际重放及d728共享TS。未清理、安装、恢复其他实验、更新Excel或上传，任务完成后停止。
