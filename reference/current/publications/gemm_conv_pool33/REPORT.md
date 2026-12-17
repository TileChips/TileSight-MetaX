# GEMM/Conv/Pool33正式current无损发布

**33项候选全部实体迁入prediction_current，33项旧current完整实体迁入history；345项保持，包括最新Normalization10。**

正式全378 MAPE **40.853570% → 38.927466%**，median APE 32.291990%，APE≤20% 124/378；>100% 7/378。

正式GEMM12 MAPE 47.888015%，Conv22 59.573419%，Pool32 54.508623%；Norm40保持48.547078%。

新正式索引SHA `0b65ff87173cb0235b09ac3195df64f634352467a54394b4fa33a46d0c4fb2fa`。上轮候选合并40.668624%基于旧af598；本次以已发布Normalization10的新83a1为基线，不覆盖其他分支成果，不把两种合并上下文混用。

迁移方式：同文件系统renameat2 NOREPLACE，旧33完整实体在各case/history/before_publish_gemm_conv_pool33_20261108_7f39a6d2/prediction_current；新33实体由runs/compiled_accounting33_20261108_251bf93d/attempts/predict_r01迁入current，原run经固定版本anchor兼容；旧anchor/registry/root报告原对象previous_routing保留，旧规范版本指向固定history。旧全局索引原对象完整归档，最后原子交换新全局索引。

完整Program/IR/billing/config/AnalysisResult/prediction/Perfetto/原model_support、comparison目录、input/output/archive冻结均原对象和原字节保留。只增加发布说明/manifest/package/publication冻结与只读verifier。没有复制或删除载荷，没有新预测/分析/重放/GPU/编译/实测/数值调参。

全部33发布＝15改善、16退化、2不变，没有按APE择优。Conv仍未解决系统性低估，Depthwise2保持原Program；共享读取完成域、数值区域末端计价仍为显式近似。原数学/loop/carry/同步及真实来源保持，具体剩余诊断见原candidate REPORT/REMAINING_DIAGNOSIS。

## 完整性验收

旧完整树4740、新原始完整树11109对象inode/SHA/mode/mtime/硬链接/链接保持。原候选28140交付成员及8483旧保护hash、99声明共享别名通过；165对既有五科学JSON重放SHA再核一致（未新跑）。旧/新publication与原archive校验通过。

345未涉及索引字典/current实体/冻结保持；前次Normalization10发布254交付对象按显式映射匹配。journal 563组成对intent/done、pending0；旧全局index原对象保存。候选根仅新增发布元数据导致root mtime/nlink例外，原内部目录/文件不变。

|case|预测us|MCPTI P50 us|旧APE|新APE|结果|
|---|---:|---:|---:|---:|---|
|109_gemm_s1_d2|261.219322|165.888000|86.273864%|57.467280%|improved|
|109_gemm_s2_d2|10318.163205|7994.624000|52.674304%|29.063771%|improved|
|129_conv1d_s1_d1|70.275845|489.472000|85.011304%|85.642520%|regressed|
|129_conv1d_s1_d2|71.879751|489.216000|84.675609%|85.307154%|regressed|
|129_conv1d_s2_d1|16.803565|74.752000|76.694283%|77.520916%|regressed|
|129_conv1d_s2_d2|16.807574|82.944000|78.991248%|79.736239%|regressed|
|130_conv2d_s1_d1|31.253127|78.208000|58.937976%|60.038453%|regressed|
|130_conv2d_s1_d2|31.257136|91.392000|64.857102%|65.798826%|regressed|
|130_conv2d_s2_d1|1.967838|18.944000|88.486216%|89.612342%|regressed|
|130_conv2d_s2_d2|2.210429|18.688000|87.030383%|88.171935%|regressed|
|132_depthwise_conv2d_s1_d1|3.300430|14.336000|76.978031%|76.978031%|unchanged|
|132_depthwise_conv2d_s1_d2|3.300430|14.336000|76.978031%|76.978031%|unchanged|
|134_grouped_conv2d_s1_d1|5.989603|20.736000|66.999727%|71.114954%|regressed|
|134_grouped_conv2d_s1_d2|6.109896|20.736000|66.419611%|70.534837%|regressed|
|138_dilated_conv2d_s1_d1|745.795989|2028.032000|61.867606%|63.225630%|regressed|
|138_dilated_conv2d_s1_d2|745.799999|2022.400000|61.761217%|63.123022%|regressed|
|144_max_pool2d_s1_d1|87.496346|128.896000|234.238846%|32.118649%|improved|
|144_max_pool2d_s1_d2|93.089969|132.864000|224.256761%|29.935897%|improved|
|144_max_pool2d_s2_d1|15.085124|38.144000|103.033243%|60.452170%|improved|
|144_max_pool2d_s2_d2|16.111624|38.400000|101.679688%|58.042645%|improved|
|146_avg_pool1d_s2_d1|1531.265617|1006.080000|52.262506%|52.201179%|improved|
|150_adaptive_max_pool2d_s1_d1|107.274034|26.624000|309.558432%|302.922303%|improved|
|150_adaptive_max_pool2d_s1_d2|107.396833|26.880000|305.657875%|299.541789%|improved|
|150_adaptive_max_pool2d_s2_d1|13.364457|13.056000|74.014578%|2.362567%|improved|
|150_adaptive_max_pool2d_s2_d2|13.590006|13.312000|70.668144%|2.088387%|improved|
|109_gemm_s1_d1|260.914579|165.248000|86.810882%|57.892731%|improved|
|109_gemm_s2_d1|10306.125888|6145.408000|98.419685%|67.704502%|improved|
|114_batched_gemm_s1_d1|3.764535|13.312000|69.399810%|71.720741%|regressed|
|114_batched_gemm_s1_d2|4.374019|13.312000|64.821351%|67.142282%|regressed|
|149_adaptive_avg_pool2d_s1_d1|1.431986|26.624000|94.606386%|94.621446%|regressed|
|149_adaptive_avg_pool2d_s1_d2|1.628465|27.392000|94.757609%|94.054963%|improved|
|149_adaptive_avg_pool2d_s2_d1|1.981457|16.384000|87.881671%|87.906145%|regressed|
|149_adaptive_avg_pool2d_s2_d2|2.382434|16.640000|88.068107%|85.682489%|improved|

CONTINUATION_INPUTS378/MIGRATION_MAP/DEPENDENCY_PROTECTION为新正式续作入口；原候选封存中的“未发布/current未变”保留当时历史事实，不能回写。所有history、单份源码tar/runtime、外置现场、804原freeze、原MCPTI/cache、d728真实共享TS均继续保护。GitHub仍原af598检查点，本轮无上传；L2采样/审核及Pow停止状态不受影响。

strict_blind仍FAIL_NOT_CERTIFIABLE/nonblind_engineering_candidate，No133/core-only/Grouped有界/aux不计价/original-only等原范围保持。发布完成后停止，不自动继续精简或校准。
