# Normalization10共享读取阶段current无损发布

**10项新候选已全部实体迁入各case prediction_current，10项旧current完整实体迁入history；其余368项及并行候选保持。**

正式Normalization40 MAPE **65.001021% → 48.547078%**；正式全378 MAPE **42.594728% → 40.853570%**，median APE 32.519360%，APE≤20% 122/378。

新正式索引SHA `83a1cd066c68072c6c0983a59541935d9117fbbb38595303e87585b5d1498f11`；旧af598207…全局索引原对象完整归档至 `/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_normalization10_20261108_b0c6e29f/current_prediction_index.json`。本次只发布上轮已冻结的10项读取阶段候选，不含另分支GEMM/Conv/Pool33候选。

旧10实体同盘NOREPLACE rename至各case/history/before_publish_normalization10_20261108_b0c6e29f/prediction_current；新10实体由各case/runs/normalization_readphase10_20261108_4a9facb6/attempts/predict_r01迁入prediction_current。旧anchor、registry、根报告原对象保存在previous_routing；旧规范锚点固定指向history，新原run通过固定新版本锚点兼容。未来换版须先同步retarget，禁止让历史科学版本漂移。

原Program、完整IR、计费视图、配置/成本政策、AnalysisResult/prediction/Perfetto、原comparison目录、原model_support.json及input/output/archive冻结均原字节、原对象保留。另加publication_model_support.json说明读取阶段近似，不覆盖原model_support。只添加发布元数据/只读verifier/新发布冻结，不重签历史科学清单。

POST_VERIFICATION：旧10完整树1412、新10原始完整树3352对象的inode/SHA/mode/mtime/硬链接和链接目标保持；原候选9589交付对象仍全量匹配，43213个旧科学/编译保护hash按显式映射匹配。旧/新发布及原archive只读verifier通过，50对原科学JSON重放SHA再核一致，未重新运行重放。

其余368项索引字典/current实体/包与发布冻结保持。前次Normalization12发布294对象按迁移映射核验，旧manifest不改；journal 172组成对intent/done、pending0。全局索引最后原子交换提交，旧索引原对象归档。

载荷复制 **0**、删除 **0**；新预测/分析/重放/编译/实测/数值调参 **0**。6项迁移fixture与1项原子索引交换fixture通过。只允许新候选根因新增发布元数据改变mtime/nlink；所有原内部目录和原文件属性/身份保持。

10项原候选全部改善；本次不重新选择结果。当前Norm40仍19项APE>50%、5项>100%，旧路线40项MAPE48.323647%，新正式48.547078%仍高0.223431pp，未称精度收敛。一个不可变共享读取窗口对应一个官方bulk Load完成域仍为显式调度近似，未认证物理预取深度、II、寄存器占用或residency；原数学、carry、同步和总流量保留，官方数值成本不改。

|case|当前预测us|原MCPTI P50 us|旧current APE|新current APE|
|---|---:|---:|---:|---:|
|087_layer_norm_fwd_s2_d1|163.001878|99.840000|195.299518%|63.263099%|
|087_layer_norm_fwd_s2_d2|167.492816|93.952000|218.586061%|78.274880%|
|089_rms_norm_fwd_s1_d1|60.985763|33.024000|181.347411%|84.671036%|
|089_rms_norm_fwd_s1_d2|61.948107|32.000000|193.357852%|93.587833%|
|089_rms_norm_fwd_s2_d1|124.229924|83.712000|127.138886%|48.401572%|
|089_rms_norm_fwd_s2_d2|128.720862|71.296000|172.993495%|80.544297%|
|091_fused_add_rms_norm_s1_d1|79.970078|49.920000|66.606727%|60.196471%|
|091_fused_add_rms_norm_s1_d2|76.953516|52.736000|51.990132%|45.922171%|
|091_fused_add_rms_norm_s2_d1|157.857639|105.088000|53.259781%|50.214714%|
|091_fused_add_rms_norm_s2_d2|151.824514|120.576000|28.569959%|25.916031%|

`CONTINUATION_INPUTS378.json`、`MIGRATION_MAP.json`、`DEPENDENCY_PROTECTION.json`、`CURRENT_CATEGORY_SUMMARY.json`为新的正式续作入口。上轮规则/科学证据与残留分析保持在原candidate campaign REPORT/FINAL_ACCEPTANCE/REMAINING19；其“未发布/current未变”是当时冻结事实，本发布另立说明。

保护全部history/current、source tar/static_source/runtime185、外置运行证据、原MCPTI/cache/804原source_freeze.original和旧d728共享TS实际目标；本发布不授权清理或继续校准/GPU。strict_blind仍FAIL_NOT_CERTIFIABLE/nonblind_engineering_candidate，No133/core-only、Pow动态次数未知及既有停止边界保持。

最终交付双遍核验回执见DELIVERY_VERIFICATION；MEMORY.final为封存前合并快照，根MEMORY另存带外最终回执。
