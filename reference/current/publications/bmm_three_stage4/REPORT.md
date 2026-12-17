# 114 BMM四项三级流水实体发布完成

按用户2026-11-15明确授权，发布run/ts_c500_bmm_three_stage4_20261114_50055654中的四个three_stage包；evidence_corrected控制、此前三阶段包及后续16/104稀疏入口实验均保留原处，不混入current。仅同盘迁移、无预测载荷复制或删除，没有新预测、重放、GPU/实测、源码或参数校准。

|case|旧current µs|新current µs|正式P50 µs|旧APE|新APE|
|---|---:|---:|---:|---:|---:|
|114_batched_gemm_s1_d1|3.670020598|4.286163723|15.872000000|76.877390%|72.995440%|
|114_batched_gemm_s1_d2|4.279504980|4.895648105|15.616000000|72.595383%|68.649794%|
|114_batched_gemm_s2_d1|319.395262964|351.175403824|359.552000000|11.168548%|2.329731%|
|114_batched_gemm_s2_d2|325.490106784|357.270247644|363.136000000|10.366885%|1.615305%|

四项MAPE 42.752051686%→36.397567679%。基于最新117已发布索引30e8eb84…，正式全378 MAPE 39.215025161%→39.147781944%，GEMM12 29.060376821%→26.942215485%。其余374项原索引字典、current根及七份关键科学/冻结文件保持，包括最新117两项和109四项；不是基于旧c94索引覆盖117的新发布。

## 模型与准确性边界

此次包含源证据已审核的rasterization2DRow10 CTA映射及统一A/B共享操作数组修正，并在evidence_corrected控制上采用同109的整块DDR→L2→SMEM三级流水。initial A/B一次、next A/B每K轮，保留A先B、源barrier/依赖和K循环，不跨barrier/跨K或与计算任意重叠。LDST是原SMEM代理，不加第四级。

三级流水是显式时序模型假设而非编译事实或硬件witness；相对evidence_corrected控制，所有leaf成本、全cache报告和完整Options/Context保持。对比旧current还包含前述源结构修正，不能把全部差额归因流水。四项DDR/L2 max_util均为1，未发布16/104稀疏入口假设，未加10µs常量或其他时延拟合。s1仍约73.00/68.65%低估，准确性未收敛。

## 具体迁移及版本定位

四旧current完整实体迁入各case/history/before_publish_bmm_three_stage4_publish_20261115_bf72e7c0/prediction_current；四个three_stage成功attempt实体迁入各自prediction_current，不覆盖合并。旧版本anchor固定history，新版本anchor固定current，新原run通过固定版本anchor兼容，不随未来current版本漂移。原registry/anchor/根case报告及旧全局报告/索引原对象完整history保留。

所有迁移使用同盘renameat2 NOREPLACE，最后EXCHANGE原子提交索引。旧索引实体在/data/c500/c500_learning/run/150Test_TS_predict_20261030/history/before_publish_bmm_three_stage4_publish_20261115_bf72e7c0/current_prediction_index.json，字节与inode身份保持。最新索引SHA **29d5d151f625e217165c14061ce42cfe8c5678c1905f71c54c3dfdd27f68f317**。CONTINUATION_INPUTS378、MIGRATION_MAP和DEPENDENCY_PROTECTION提供后续本地selection/artifact_locations与固定版本续作入口。

原Program、Options/Context、完整AnalysisResult、prediction/Perfetto、IR与源证据、科学input/output/archive freeze及历史manifest原字节均保留；只添加发布说明、正式比较投影、测量绑定和发布冻结，不重签科学清单。新current的source_review明确绑定真实多源审核，移除无对应本地文件的旧compiled_accounting索引hash，保留原源证据在history及前轮科学包中。

## 复验与交付

- 6项迁移安全fixture及1项索引原子交换fixture通过；本轮无TS analyze/目标runtime导入。
- 四旧完整树1388对象、新原始树1320对象逐SHA/inode/dev/mode/mtime/nlink/链接身份保持；新包根仅增加发布元数据，不能把根目录新增条目造成的mtime/nlink变化冒称科学文件变化。
- 原科学交付4557成员在兼容原路径全量hash匹配；四候选input/output/archive及新旧publication只读审核通过。原8预测/8重放/40对科学JSON及41测试为前轮已封存回执，本轮未重跑或重复宣称新执行。
- 378 current及4旧history正式测量绑定核验通过，374未发布case字典/current根/7关键文件保持；88对journal闭合，pending0。旧比较绝对路径只按本次old_payload精确映射建立只读视图，不修改旧索引或科学JSON。
- NONPUBLICATION_AND_PRIOR_GROUPED_VERIFICATION保存四控制、完整稀疏实验和117current原文件保持，以及1277项既有117发布清单按两项全局对象迁移的严格身份核验。所有history/原测量/缓存/原source_freeze.original及d728实际共享TS依赖继续保护，不清理、不安装或上传。

实测仍为用户接受的MCPTI-backed Kineto Activity排L2 P50汇总，100样本/例是来源声明、本地新raw0/新binary未增加独立认证。original-only、非盲、aux不计价及新shape/Pow/L2停止状态保持。MEMORY已合并最新正式索引，发布完成后停止，不自动继续校准或精简。
