# Reduction12正式current无损迁移发布

用户授权的12项全部发布，包含6改善和6退化，不按误差择优。只迁移，不复制或删除科学载荷。

全378正式MAPE：42.459407% → **42.655005%**；median APE 32.637572%；APE≤20% 122/378。
Reduction80正式MAPE：46.586126% → **47.510325%**；APE>50% 31/80，APE>100% 0/80。

正式索引SHA：`2d3eaf5c330474b57bc094bfd3ec03fc617e3742e65ddf61e0dc0d67c891a0eb`。原be0a929e…索引原对象保留于 `/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_reduction12_20261108_72c3abf1/current_prediction_index.json`。

12旧prediction_current完整实体迁入各case/history/before_publish_reduction12_20261108_72c3abf1/prediction_current；12新包从runs同盘NOREPLACE迁入current。旧版本anchor/registry及根报告原对象在previous_routing保留，规范旧anchor固定history；新run通过固定新anchor继续可达。

候选原comparison目录、原科学JSON、Program/IR/配置/AnalysisResult/预测/Perfetto和input/output/archive冻结全部原字节保留。仅新增发布元数据及只读核验入口；全局索引最后原子交换提交。

旧完整树1732对象、新原始完整树4012对象的inode/hash/mode/mtime/硬链接及链接目标保持。366未涉及case索引字典、current实体和freeze保持。原候选11172交付成员全量复核，60对既有科学重放SHA相等；没有重跑。journal 182组成对动作，pending0。

6项小shape回退与整体Reduction MAPE升高如实保留。物理native/SFU容量、ISA融合及依赖/重叠证据不足的限制保持；strict_blind=FAIL_NOT_CERTIFIABLE/nonblind_engineering_candidate。该次发布不代表准确性收敛，不改官方模型或数值成本。

载荷复制0、删除0、新预测/重放/实测/数值调参0。迁移安全6项及索引原子交换1项测试通过。候选已有comparison导致第一次只读预检拒绝的记录见PRECHECK_NOTE，实际包未受影响。

保留原MCPTI/cache/source_freeze.original、所有history、源码tar/runtime及d728cf31/shared/ts。Normalization28候选与Pow停止边界不变。本轮不授权清理。

| case | 新预测μs | MCPTI P50 μs | APE |
| --- | ---: | ---: | ---: |
| 077_logsumexp_s1_d1 | 21.750668 | 16.384000 | 32.755543% |
| 077_logsumexp_s1_d2 | 21.109106 | 16.896000 | 24.935521% |
| 077_logsumexp_s2_d1 | 40.226689 | 58.880000 | 31.680216% |
| 077_logsumexp_s2_d2 | 38.622782 | 60.672000 | 36.341669% |
| 078_softmax_s1_d1 | 45.480853 | 28.160000 | 61.508712% |
| 078_softmax_s1_d2 | 45.962025 | 30.720000 | 49.615968% |
| 078_softmax_s2_d1 | 77.617970 | 121.600000 | 36.169432% |
| 078_softmax_s2_d2 | 78.820900 | 116.480000 | 32.330958% |
| 079_log_softmax_s1_d1 | 41.230502 | 23.552000 | 75.061573% |
| 079_log_softmax_s1_d2 | 41.711674 | 25.088000 | 66.261454% |
| 079_log_softmax_s2_d1 | 64.874935 | 106.240000 | 38.935491% |
| 079_log_softmax_s2_d2 | 66.077865 | 99.584000 | 33.646103% |
