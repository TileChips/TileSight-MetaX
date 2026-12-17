# Reduction R7 正式发布

Reduction 发布 79 项（35 项 CTA 交错、44 项无交错机会），079_log_softmax_s1_d2 保持原正式预测。Reduction80 MAPE 34.758512% → 24.673126%，APE 几何均值 20.093062% → 14.993552%，全 378 MAPE 24.651455% → 22.516982%。79 个原 current 实体已迁至各 case 的 history/before_publish_c500_reduction79_publish_20261207_kdEULV1o/prediction_current。79 次从正式路径使用交付库重放，237 对完整输出一致，299 条其他索引记录及全部 378 个实测绑定核验通过。

逐项迁移见 MIGRATION_MAP.json，物件核验见 INVENTORY.json，事务顺序见 journal.jsonl。6 个冻结后改动的编译前端文件均不在预测读取集合中，详见 LIBRARY_CHECK.json。

正式索引 SHA256 为 f72bb103e31714338a378b9e892fdf2c8aa8d9fe9c437f3de8146b5031c13ac4。
