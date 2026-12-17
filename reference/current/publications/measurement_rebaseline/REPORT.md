# 协作者排L2实测正式替换与预测比较更新

已完成378项正式实测基线替换，当前正式MAPE由38.927466%变为40.828873%，增加1.901407个百分点。预测Program和latency保持，未重新预测、实测或调参。

## 正式入口

- 全局预测/APE索引：/data/c500/c500_learning/run/150Test_TS_predict_20261030/current_prediction_index.json。SHA `7265232540e12fef6dca3393bd8533c484ce0c1940db3cd7b23f09e7d63c9e25`。
- 全局正式实测索引：/data/c500/c500_learning/run/150Test_TS_predict_20261030/current_measurement_index.json，固定指向新基线版本。
- 新实测版本根：/data/c500/c500_learning/run/measurements/c500_l2_retest_20261109_71d0ec89，378个case各有measurement.json、configuration_alignment.json、measurement_freeze.json；来源Excel永久保存一次于source/source.xlsx。
- 每case的prediction_current/measurement_current、comparison_current、measurement_report.md与measurement_publication.json为本轮正式比较入口。新比较实体位于本case/runs/measurement_l2_20261109_71d0ec89/comparison/，全部已有预测科学包仍是current实体。
- 更新后的Excel：/data/c500/c500_learning/else/predictions378_正式预测_排L2实测_20261109.xlsx。保留上传表A–M的原数据/样式，新增N–R预测、新APE、差值及旧基线对照列；新增正式汇总sheet。原上传附件与旧Excel未改。
- 完整378项Markdown：PREDICTIONS378.md；CSV：predictions378.csv。

## 实测与预测的口径

用户明确接受并授权采用附件E列核心kernel P50（μs，排L2）；378唯一case、threads/num_per_thread/grid/block与现归档一致。表内正式索引SHA等于原0b65；预测逐项来自该索引及冻结prediction.json。10项E/F不同，未将整次Op包络作为核心预测分母。

新测量是协作者报告的MCPTI-backed Kineto Activity P50；500 warmup/100正式样本、计时外前后32MiB容量驱逐等协议按来源登记。本地只持有Excel汇总，raw样本可用/独立核验均0；不伪造operator_activities.csv、原生trace或37800条新活动。来源提供的Git/二进制身份缺口如实保留，展示配置对齐不冒称新二进制逐字节同一。本次是用户正式采纳新测量，而非重新宣称本地采集通过。

旧原生实测root、原measurement_evidence、全部旧comparison、Program/IR/config/AnalysisResult/prediction/perfetto及input/output/archive/package/publication冻结原路径原字节保持。它们用于旧阶段与重放，不再是当前正式APE分母；因此不倒改旧科学JSON内部的旧时延或历史not_run标签。当前状态由新overlay、比较freeze与全局索引表达。

## 发布、归档和无损核验

- 378项原current共74,993对象逐inode、SHA、mode、mtime、硬链接、符号链接及目标身份前后核验保持；只允许current根目录因新增指针/overlay发生mtime变化，根inode/mode/nlink保持。
- 原378项publication只读verifier全部通过，新378项测量overlay verifier全部通过。原校验源码未改，SHA在相同inode/size/mtime/ctime时缓存复用。
- 旧378个case根prediction_report.md原对象同盘NOREPLACE迁入case/history/before_measurement_l2_20261109_71d0ec89/。旧全局0b65索引原对象完整归档于预测根同名history；原预测包未搬运、未复制。
- 全局正式索引最后RENAME_EXCHANGE原子提交，新旧对象均保存；发布锁、活跃可写FD检查、NOREPLACE、fsync与成对journal共2649组动作，pending0。5项实际原子交换/拒绝覆盖/恢复/链接fixture通过。
- 所有原科学冻结未重签；新measurement_freeze/comparison_freeze/overlay是新测量版本的独立冻结，绑定原预测hash及源Excel SHA，不冒称新prediction freeze。
- Decimal80与独立float重算一致、与上一轮推演一致；Excel378行预测、新E列实测和新APE均匹配新正式索引，所有原始A–M单元格值/样式保持。

初次全量后验核验已通过；清理只读辅助脚本的无效语句并强化run_id复核后，r02因派生回执已存在而被独占创建保护拒绝，未覆盖产品数据。原源码、初次回执与失败日志保留，独立归档派生回执后r03再次全量通过；正式发布代码、预测和新旧实测数据不因该IO问题变化。

## 依赖与后续边界

DEPENDENCY_PROTECTION、MIGRATION_MAP、CONTINUATION_INPUTS378、SOURCE/BASELINE_FREEZE及POST_VERIFICATION为续作入口。保护所有新旧current/history、case本地新比较、原始实测/缓存/804份source_freeze.original、共享runtime/source tar及真实d728cf31/shared/ts。旧清单若含0b65全局索引或旧case根报告，按本事务精确映射定位其原对象；不重新签旧清单。

本轮只导入一份33,454B外部源附件，不复制任何预测载荷、删除文件或运行analyze/replay/GPU/JIT/安装/参数校准。No133 core-only/Grouped有界见证/aux不计价/original-only、FAIL_NOT_CERTIFIABLE/nonblind及Pow/L2设备停止边界保持。后续校准应显式选择新测量基线，不能把旧原生样本与新排L2汇总混算。

交付manifest双遍封存结果见DELIVERY_VERIFICATION；带外SHA见DELIVERY_SHA256.txt。
