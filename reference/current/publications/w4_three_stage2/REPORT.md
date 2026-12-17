# 120 W4两项三级流水：已正式发布current

用户明确授权“更新至current”，本次仅发布w4_three_stage2_20261115_9da53e36的两个three_stage/predict_r02包。两个旧current完整实体迁入各case/history/before_publish_w4_three_stage2_publish_20261115_21d386e3/prediction_current，新包实体迁入prediction_current。原evidence_corrected控制、失败准备r01及所有历史保持。仅同盘renameat2 NOREPLACE，最后EXCHANGE原子提交全局索引；载荷复制0、删除0、新预测/重放/GPU/实测/成本调参0、原科学JSON/manifest改写0。

| case | 当前预测µs | 原current APE → 当前APE |
|---|---:|---|
| 120_gemm_w4a16_s1_d1 | 2.397878 | 55.753729% → **55.396608%** |
| 120_gemm_w4a16_s2_d1 | 4.947542 | 42.271830% → **41.435342%** |

W4两项MAPE 49.012779141%→48.415975148%；正式GEMM12 26.942215485%→26.842748153%，全378 39.147781944%→39.144624251%。其余376索引字典/current根/7个关键科学及冻结文件保持，包含109、117和已发布114四项；本次没有其他case新预测。

新正式索引SHA `11b29ccf3a2dfc969e1bfa8f24b2137fa44b4ada5abbad33b8adcde84db5a92a`；旧索引原对象完整在`/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_w4_three_stage2_publish_20261115_21d386e3/current_prediction_index.json`。当前正式明细PREDICTIONS378.md、CONTINUATION_INPUTS378/MIGRATION_MAP/DEPENDENCY_PROTECTION为入口。原版本anchor固定history、新版本固定本次current，旧registry/根报告/全局报告路由原对象均完整history保留；原成功run通过固定anchor兼容，未来不能随current漂移。

原共698旧对象与660新候选原始对象SHA/inode/dev/mode/mtime/nlink/链接无损，原2812科学交付成员及输入/输出/archive冻结全部匹配。378 current＋2旧history正式实测绑定通过，46对journal闭合/pending0；6迁移fixture＋1原子索引fixture通过。全部原包/历史科学清单保持原字节，不重新签名。每新current追加独立publication_manifest/package/publication冻结和只读verify_publication，不覆盖原科学freeze。

保持同109/117的显式整块DDR→L2→SMEM两任务时序假设，仅对每K128轮activation→packed_weight搬运窗口生效；scale/zero、INT4解码/FP16舍入与sub+mul、shared读取、MMA、barrier、K循环、全部原leaf成本/缓存完整报告/Options/Context保持。LDST是SMEM同一代理，不另加第四级。假设不是编译事实或硬件witness，仍55.40%/41.44%低估，不称准确性收敛；不按残余差额补常数或套BMM稀疏入口预算。

原科学实验4CPU＋4独立重放/20完整科学JSON对/28最终测试仅核已有交付记录，发布不再执行这些流程。正式实测为同一用户接受的MCPTI-backed Kineto Activity排L2 P50汇总5.376/8.448µs，100样本/例为来源声明，本地新raw0/新binary资源同一性缺口保持。original-only/aux排除/非盲FAIL_NOT_CERTIFIABLE及停止的新shape/Pow/L2边界保持；保护全部history/cache/MCPTI/804原freeze/单份源码runtime/外置重放及d728实际TS。任务完成后停止，不自动继续校准、清理、GPU/采样、安装、Excel或上传。
