# 最小写 R8 的 launch 参数适配

2026-11-25 北京时间。候选预测基于正式方向 2 冻结模型，附件声明 50 项 R8，逐元素 16 项，归约 34 项。逐项对齐 case ID、实际 grid/block、threads、已配置的 num_per_thread、正式核心 Activity P50 和唯一的核心 launch。测量沿用已归档的合作者 MCPTI-backed 汇总。

## 计价与验收

- 原始探针 P50 为 2.560 µs，扣除原模型写服务后的冻结补差为 2.5590829749474158 µs。
- 从原始无 R8 Store 条目的 Program 和 Context 开始，只替换 Options.kernel_launch_s。host_dispatch_s 为 0。
- 对测量绑定的核心 launch 读取 total_s × 1e6。所有候选的 kernel_body_s 等于正式冻结值，launch_overhead_s 等于一份补差。
- 50 项正式控制 AnalysisResult 复现通过。50 项候选和 50 项独立 CPU 重放共 150 对 AnalysisResult、prediction、Perfetto 逐字节一致。
- 相比合作者旧 R8，最大预测差为 3.553e-15 µs，最大 APE 差为 2.176e-14 个百分点。候选 MAPE 15.062036%，几何平均 APE 6.814621%。
- 附件中的 4 项 reduce_any / reduce_all s1 的实际配置偏离预设。四项均用已归档的实际配置对齐，完整清单见 AUDIT50.json。
- 在本地正式 378 项基线上，仅替入这 50 个候选时，MAPE 从 33.437993% 变为 29.845801%，几何平均 APE 从 19.692673% 变为 16.513250%。这是候选汇总，未发布。

## 入口

COMPARISON50.csv 保存逐项复核及各 case 候选路径。对应候选采用独立的 configuration.json、input_freeze.json、cpu 和 replay 输出及 comparison.json。run_r8_launch.py 是适配和 CPU 重放脚本。frozen_ts 保存按源哈希去重的两套正式源码闭包。FILES.sha256 以工程根为基准，覆盖本轮汇总、源码快照和 50 份候选目录。

正式索引 SHA256 为 41d7d87021e1feaa99e64352d370475a1dde135b652913467a8cd58453eaf04a。所有候选独立归档于原 case 的 runs 子目录。
