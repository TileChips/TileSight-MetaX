# 109_gemm_s1_d1 最新缓存预测已正式发布

新预测包从原run实体迁入prediction_current；原current整体实体迁入history。预测载荷复制0、删除0，没有新预测、重放、GPU、编译、实测或校准。

- 当前包：`/data/c500/c500_learning/run/150Test_TS_predict_20261030/109_gemm/109_gemm_s1_d1/prediction_current`
- 旧包完整归档：`/data/c500/c500_learning/run/150Test_TS_predict_20261030/109_gemm/109_gemm_s1_d1/history/before_publish_gemm109_cache_20261110_e7a25d91/prediction_current`
- 当前预测175.226129014571 µs；正式MCPTI-backed汇总P50 171.52 µs；APE2.160756188533%。
- 全378正式MAPE40.828873476995% → 40.696708701850%；其余377项索引字典、current实体和预测/package/publication冻结保持。
- 当前索引SHA256：`fc5a56f1a07f527f6a3e0c853a12d9fbbdef47dbc6bd1193f00bb3db4a881d1c`。原72652325…索引原对象完整迁至`/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_gemm109_cache_20261110_e7a25d91/current_prediction_index.json`。

## 无损及依赖核验

6个迁移fixture及1个原子索引fixture通过。以同盘renameat2 NOREPLACE迁移包，EXCHANGE最后提交索引；旧版本anchor指向固定history，新版本anchor指向current，原新run路径以兼容链接保留。旧anchor/registry/根case报告和旧全局报告路由的原对象均留在各自history；原科学JSON及manifest不改写、不重签。

独立复验：旧整树349、新原始整树328对象的SHA、inode/device、权限、mtime、硬链接及链接目标保持；新包仅根部新增发布/路由元数据。旧/新publication验证及新原科学冻结通过；候选586项封存交付仍匹配。378项正式实测绑定和旧history实测绑定通过，24组成对journal、pending0。

候选冻结`comparison/`与report.md保留原字节。新增`current_comparison/`为冻结比较结果的发布投影，`comparison_current`和全局comparison_result统一指向它；`measurement_current`继续使用原正式实测目录。原report.md或prediction.json中的候选阶段文字不重写，正式状态见publication_report和当前索引。新发布manifest/package/publication冻结与旧科学冻结分别存放；measurement overlay另由当前索引与publication冻结绑定。

实测沿用协作者MCPTI-backed Kineto Activity汇总，声明100样本，本地新raw=0。A/B命中率仍为现有tile-atomic/SDCM与声明调度假设下的估计；original-only、非严格盲化、aux不计价及KI/occupancy/tail等既有限制保持。本次发布不代表物理模型全面认证。

## 续作与核验入口

- PLAN.json、MIGRATION_MAP.json：原对象移动与兼容路由。
- POST_VERIFICATION.json、inventory/old.json、inventory/new.json：无损证据。
- CONTINUATION_INPUTS378.json：current本地selection/artifact_locations/固定版本入口。
- DEPENDENCY_PROTECTION.json：旧history、源码归档、运行闭包及历史共享依赖保持；无清理授权。
- verify_publication.py位于新current，提供只读发布包核验；原verify_archive.py继续验证冻结科学输入/输出。
- 当前全局报告：`/data/c500/c500_learning/run/150Test_TS_predict_20261030/current_prediction_report.md` → 本事务PREDICTIONS378.md。历史Excel/CSV保持原发布快照，不冒称已更新本次单case结果。

并行M=3隔离实验不在本次写入范围，未恢复或改变它；后续保护核验应按本事务映射解释109旧current迁移和正式索引的授权变化。发布完成后停止，不自动继续预测、校准、清理或同步远端。
