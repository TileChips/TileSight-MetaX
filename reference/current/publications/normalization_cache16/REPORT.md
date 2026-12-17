# Normalization16缓存候选正式current无损发布

**全部16项新候选已实体迁入prediction_current，旧16项current完整实体迁入history。包括14项目标和2项既定对照，全部保留，没有按APE选择。其余362项保持。**

正式Normalization40 MAPE **51.384151% → 42.955345%**；正式全378 MAPE **40.259709% → 39.367772%**，median APE 34.577651%，APE≤20% 128/378、>100% 3/378。GEMM12 MAPE33.240014%保持；本次未发布或重算其他类别候选。

新正式索引SHA `c400640e4d0453ddb000af83c496079876c1be140bf88093f04cd8b2beba79fd`。旧bbaa49ee…全局索引原对象完整保存在 `/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_normalization_cache16_20261112_c72a4d8e/current_prediction_index.json`；根current_prediction_report.md指向本事务PREDICTIONS378.md。历史Excel/CSV与原候选报告保持原字节，未同步远端。

## 无损迁移与验证

旧16完整目录同盘renameat2 NOREPLACE至各case/history/before_publish_normalization_cache16_20261112_c72a4d8e/prediction_current，新16从runs/normalization_cache16_20261112_6f4a09c3/attempts/predict_r01实体迁入current。旧anchor/registry/根case报告原对象均previous_routing保留，旧规范版本锚点固定history；新原run经固定新版本anchor兼容。未来换版须先将本版本迁history并更新其registry/anchor，不能让历史重放随current漂移。

6迁移fixture＋1原子索引fixture通过。旧整树5158、新原始整树5228对象SHA/inode/device/mode/mtime/nlink/链接目标匹配，原所有文件保持。新根仅因增加发布元数据改变mtime/nlink，原所有内部目录保持。原Program/完整IR/billing/config/数学与依赖同步/原model_support/科学JSON/原comparison/input-output-archive冻结均未覆盖、重写或重签。新publication_model_support等为单独补充，不替代旧科学文件。

原候选10358交付成员仍通过原路径固定别名全量核验；7373个原保护对象和上次GEMM11发布5677对象通过显式最长前缀迁移映射核验。16套原archive/input/output和新旧publication通过；80对既有完整科学JSON重放SHA再核相等，没有新重放。

全部378当前正式测量绑定、16旧history绑定均通过；其余362索引字典/current根inode与7个关键科学/冻结文件逐项保持，不冒称362整树重扫。340组成对intent/done，pending0。全局索引最后EXCHANGE原子提交，再完整归档旧索引原对象；旧全局报告路由也原对象归档。

## 当前预测与测量

新current_comparison/comparison_current与索引comparison_result统一指向同一正式比较；measurement_current仍是原正式排L2汇总，没有新实测。旧measurement_evidence与新comparison下已冻结测量摘要保持，旧current的measurement_publication原对象history保留；新measurement_publication绑定本轮新预测hash/发布包与相同测量freeze。来源为用户接受的MCPTI-backed Kineto Activity核心P50，100样本是来源声明，本地新raw0。

|case|范围|原预测us|当前预测us|正式P50 us|原APE|当前APE|
|---|---|---:|---:|---:|---:|---:|
|087_layer_norm_fwd_s1_d1|目标|76.224895|64.024148|33.024000|130.816663%|93.871571%|
|087_layer_norm_fwd_s1_d2|目标|75.904113|63.703366|33.024000|129.845305%|92.900213%|
|087_layer_norm_fwd_s2_d1|目标|163.001878|138.600384|97.536000|67.119708%|42.101771%|
|087_layer_norm_fwd_s2_d2|目标|167.492816|143.091321|92.928000|80.239342%|53.980847%|
|089_rms_norm_fwd_s1_d1|目标|60.985763|54.885389|31.744000|92.117449%|72.900042%|
|089_rms_norm_fwd_s1_d2|目标|61.948107|55.847733|29.952000|106.824608%|86.457442%|
|089_rms_norm_fwd_s2_d2|目标|128.720862|116.520115|70.144000|83.509440%|66.115583%|
|091_fused_add_rms_norm_s1_d1|目标|79.970078|73.869705|48.384000|65.282073%|52.673828%|
|091_fused_add_rms_norm_s1_d2|目标|76.953516|70.853142|50.944000|51.055111%|39.080446%|
|091_fused_add_rms_norm_s2_d1|目标|157.857639|145.656891|104.448000|51.135147%|39.453979%|
|092_fused_add_layer_norm_s1_d1|目标|110.260557|98.059810|50.432000|118.632133%|94.439662%|
|092_fused_add_layer_norm_s1_d2|目标|114.109933|101.909185|50.944000|123.990917%|100.041586%|
|092_fused_add_layer_norm_s2_d1|目标|215.013991|190.612497|112.000000|91.976778%|70.189729%|
|092_fused_add_layer_norm_s2_d2|目标|222.712741|198.311247|101.632000|119.136435%|95.126778%|
|089_rms_norm_fwd_s2_d1|对照|124.229924|112.029177|83.200000|49.314813%|34.650453%|
|091_fused_add_rms_norm_s2_d2|对照|151.824514|139.623767|120.320000|26.183938%|16.043689%|

本批16项均改善，但14目标仍11项APE>50%、092_s1_d2为100.041586%；不称准确性收敛。缓存率仍为tile-atomic/SDCM及继承静态调度下的模型估计，不是实测命中率；数值成本、真实数学/依赖/同步与原阶段/资源近似保持。No133/core-only、Pow/Grouped既有范围、original-only、aux不计价及FAIL_NOT_CERTIFIABLE/nonblind等限制不因发布而解除。

## 续作与停止边界

PLAN/inventory/MIGRATION_MAP保存完整新旧对象及路径；CONTINUATION_INPUTS378与DEPENDENCY_PROTECTION是最新正式入口。current本地selection/artifact_locations/cache_plan及稳定registry用于后续工作，不追已裁剪的过渡physical_path。保留全部current/history、源码归档、runtime、外置重放、原MCPTI/cache/804 source_freeze.original和d728实际共享TS。

载荷复制 **0**、删除 **0**；新预测/分析/重放/GPU/JIT/编译/实测/数值调参 **0**。原科学报告“候选/未发布”文字保留为当时事实，正式状态由本次publication_report/current_comparison和索引说明。发布完成后停止，不自动继续校准、清理、采样或上传。

交付最终双遍核验以DELIVERY_VERIFICATION为准；MEMORY.final为封存前合并快照，根MEMORY另留带外完成回执。
