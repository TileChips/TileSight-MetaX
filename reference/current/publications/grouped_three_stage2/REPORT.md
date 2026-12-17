# 117 Grouped两项三级流水：正式发布完成

用户明确授权将两项three_stage候选更新current。两旧current完整实体迁入各case/history/before_publish_grouped_three_stage2_publish_20261114_8447a4d7/prediction_current；两新包从runs/grouped_three_stage2_20261114_c2878a3f/three_stage/attempts/predict_r01实体迁入prediction_current。evidence_corrected控制组、全部失败记录及其他BMM候选保持原样。本次只同盘renameat2 NOREPLACE，最后EXCHANGE原子提交全局索引，载荷复制0、删除0、科学JSON/历史manifest改写0、新analyze/重放/GPU/实测/调参0。

| case | 原APE | 当前预测µs | 当前APE |
|---|---:|---:|---:|
| 117_grouped_gemm_s1_d1 | 40.694639% | 2068.498718 | 27.850048% |
| 117_grouped_gemm_s1_d2 | 40.792854% | 2080.688406 | 28.060815% |

两项MAPE40.743746347%→27.955431682%；全378正式MAPE39.282688202%→39.215025161%，GEMM12为29.060376821%。两项仍约28%低估，准确性未收敛，不按误差择优规则或补常数。

新正式索引SHA `30e8eb84d7c9a36392035a3a9781b64c3349e9e447c4c13a997464767cd7c644`；旧c94ea4bc索引原对象在`/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_grouped_three_stage2_publish_20261114_8447a4d7/current_prediction_index.json`。当前正式报告见本事务PREDICTIONS378.md，CONTINUATION_INPUTS378/MIGRATION_MAP/DEPENDENCY_PROTECTION记录当前本地selection、artifact_locations、稳定版本路由及保护依赖。

保持同109引擎的显式整块DDR→L2→SMEM时序假设，Grouped按127轮Bnext→Acurrent真实顺序绑定两任务，B0/尾A127、gate、双缓冲、循环、barrier和原leaf成本/缓存完整报告/Options/Context原字节保持。此为模型假设，非编译事实或硬件witness；不采用114稀疏入口策略、不调命中率/带宽/occupancy。原候选not_run/未发布文字保持冻结时事实，当前状态由新增publication_report/current_comparison及正式索引表达。

无损核验旧698＋新原始658对象SHA/inode/dev/mode/mtime/nlink/链接保持；原2405科学交付成员、全部输入/输出/archive冻结及原重放对照保持。378当前和2旧history正式测量绑定通过，其他376索引字典/current实体及7个关键科学/冻结文件不变。46对journal操作闭合、pending0；6迁移fixture＋1原子索引fixture通过。原版本anchor改为固定history，新版本anchor固定current，旧routing/registry/根报告/全局报告原对象全部history保留；候选原run通过固定anchor兼容。

本轮仅复核既有4CPU/4重放/20科学JSON对及46测试交付记录，没有重跑这些科学流程。正式测量为用户接受的MCPTI-backed Kineto排L2 P50协作者汇总，100样本/例为来源声明、本地新raw0；非盲/原配置/Grouped有界见证/aux排除和原资源认证缺口保持。保留全部history、cache、原测量、804原freeze、源码/runtime/外置重放和d728实际共享TS，不恢复新shape/Pow/L2实验，不清理/安装/上传。发布完成后停止。
