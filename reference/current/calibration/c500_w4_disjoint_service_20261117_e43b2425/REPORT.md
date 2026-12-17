# 120 W4A16：独立读取服务微基准及Context预算校准

两原配置均完成真实GPU独立微基准、冻结输入、官方CPU预测与独立进程重放。**s1改善、s2退化，两个结果全部保留，未发布current。**

## 测量对象与地址约束

- s1：grid2×4×1、8CTA；s2：grid8×8×1、64CTA；均128thread/CTA，warp64。
- 每CTA单K128步读取activation4096B（每线程2次16B）、packed weight2048B（每线程1次16B）、scale128B（前32线程各4B）、zero32B（前32线程各1B），合计6304B。
- 每CTA四种输入各有独立、两两不重叠区域。s1连续lane映射、s2原lane步幅保留，只改变CTA基址为私有区域；A/packed/scale/zero不同活跃分配在宿主机校验不重叠。
- 请求量＝唯一读取量：s1为50432B（49.25KiB），s2为403456B（394KiB）。没有复用率、去重倍率或目标命中率修正。
- 计时内只执行一轮一遍，不执行MMA、dequant、shared访问或正式barrier；每CTA额外16B checksum写单列、不计入读取分子。地址/控制和辅助输出开销保留在有效活动时长内，不冒称纯硬件服务率。
- s2目标仍运行真实2轮K，独立微核只测每轮粒度；没有为了计时稳定重复放大单样本任务量。

TARGET_CONFIGURATIONS保留两目标配置与原MACA hash。ADDRESS_DISJOINTNESS用线程枚举证明，verify_results用独立行/字节枚举复核。源/LLVM中两次16B activation、一次16B packed、掩码下4B scale与1B zero的volatile读取均保留。物理ISA宽度未另作认证。

## 固定采样与预算

两配置每种cold/hot预登记固定3批，每批500warmup、100原生MCPTI ActivityKernel8目标样本，共1200条正式样本。64MiB驱逐或同负载预热在每次目标活动之外。每组全部300样本合并取P50，未选择最快批次或按APE挑数值。

| 配置 | 服务 | 单步读取B | 各批P50 us | 合并P50 us | 总预算GB/s |
|---|---|---:|---|---:|---:|
| s1 / 8 AP | cold | 50432 | [3.584, 3.584, 3.584] | 3.584000 | 14.071428571 |
| s1 / 8 AP | hot | 50432 | [3.328, 3.328, 2.816] | 3.072000 | 16.416666667 |
| s2 / 64 AP | cold | 403456 | [4.096, 4.096, 4.096] | 4.096000 | 98.500000000 |
| s2 / 64 AP | hot | 403456 | [3.328, 3.328, 3.328] | 3.328000 | 121.230769231 |

吞吐统一十进制GB/s。s1热态三批P50为3.328/3.328/2.816us，全部原始300样本合并中位数为3.072us；合并结果不是三个P50的平均数或中位数，也没有删去慢批。s2三批冷热P50分别一致。

同编译目标函数的AP/atomic见证通过8/64个活跃AP和8/64重叠CTA；formal hold=0，诊断spin/barrier不执行。认证范围为匹配函数见证，非每条正式活动的SM-ID trace。微核资源按runtime记录，不伪造目标寄存器/shared资源。GPU UUID5a564945-9f1f-956d-beca-53271999d71f及SDK/driver/compiler记录在ENVIRONMENT；未改变时钟、驱动或环境。热态按用户既定决定用于L2建模，L1绕过证据未升级。

旧长流式V1使用：s1 DDR75.344723903/L2134.825063053GB/s，s2 DDR504.481288489/L21006.831228303GB/s。本次小粒度微核服务预算明显较低；并发、128线程、发射结构和短任务固定开销均不同，不能把全部差距只归于字节数。

## 预测与APE

仅通过现有Context.max_util=本次总Bps/冻结架构原Bps替换DDR/L2总预算，oracle再唯一除active_AP×residency。没有注入前除AP，没有新增Context字段、TS接口、模型、架构或默认政策改动。目标Program/IR、真实TileAccess、完整缓存报告、数学/解码/MMA/loop/barrier/资源及其他成本保持。目标跨CTA复用仍由TS处理，未采用微核私有地址替换目标地址。

| case | 原current us | 长流式V1 us | 本次us | 原正式P50 us | current APE | V1 APE | 本次APE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120_gemm_w4a16_s1_d1 | 2.397878344 | 3.043184812 | 7.161466728 | 5.376000 | 55.396608% | 43.393140% | 33.211807% |
| 120_gemm_w4a16_s2_d1 | 4.947542299 | 5.707429802 | 12.632857421 | 8.448000 | 41.435342% | 32.440462% | 49.536665% |

两项MAPE：current 48.415975148% → 本次 41.374235620%；相对长流式V1 37.916800637%，本次反而退化。两项均由低估变为高估，不称为误差已收敛；不根据APE择优混用预算。

## 变化归因与适用限制

INDEPENDENT_ATTRIBUTION2用原服务量独立计算两job的DDR→L2→SMEM三级递推，以及scale/zero和Store增量；所有其余成本保持，完整预测差额闭合：

| case | 窗口增加（含K轮数）us | scale＋zero增加us | Store增加us | 总增加us |
|---|---:|---:|---:|---:|
| 120_gemm_w4a16_s1_d1 | 4.109750756 | 0.076820087 | 0.577017541 | 4.763588384 |
| 120_gemm_w4a16_s2_d1 | 6.897836832 | 0.163378571 | 0.624099720 | 7.685315123 |

s1目标DDR读取20800B/L2读取50432B、写8192B；s2完整2K的DDR读取100864B/L2读取806912B、写65536B，缓存报告均与current完全相同。

[verified] 本次读服务仍通过现有读写共享Context预算接入，所以C写也随之缩放，额外贡献约0.577/0.624us；并未独立测量C写吞吐。新窗口沿用原显式三级流水假设，未改变其结构。

[hypothesis] 短微核有效时间含地址/控制和固定活动开销，把端到端读取吞吐再拆成逐Load、逐层服务并套用既有三级规则，可能重复吸收部分开销；总预算也没有独立表达不同读取宽度/scale-zero掩码的服务能力。s2退化暴露了该预算外推的适用限制，但没有独立证据可将残差归为某个固定时延或调整命中率/节点/带宽。此次保持全部测值及退化，不追加拟合。

## 冻结、重放、并发发布协调

测量源码/协议先冻结，再采样；测量结果与合并预算先封存，再进行两目标输入整批冻结，pin=3081b7cef553e1a63128cb80f8e3310422ab838f49bf6196d92d39d7dc997861。2次实际官方CPU analyze、2次真实独立进程重放完成，Program/configuration/AnalysisResult/prediction/Perfetto五份完整科学JSON共10对逐字节相等，全部输出冻后再比较。未运行目标GEMM GPU或采集新目标P50；使用原正式MCPTI-backed协作者汇总，原始target raw本地缺口保持。

采样后的首次保护检查如实失败：另一对话分支同期发布了114两项，导致全局索引11b29ccf…变为33198346110ed2b653ead8201059fa0ce5cba73e0ad02222ba36118368e7a566。旧索引原对象保留history；全378中仅114两项变化，W4与其余376项一致，2764其他保护文件未变。原FAILURE_measure/PROTECTED_BEFORE保持，CONCURRENT_INDEX_RECONCILIATION与独立finalize_measurement核对后只完成CPU封存，无重跑GPU或改写索引。

首次独立归因脚本对s2错误地将scale绝对起点与相对pipeline时长比较，遗漏K循环已有barrier前缀；原稿/失败记录保留。修正只核对原新前缀相等及三级时间差，未改Program/配置/AnalysisResult/预测或输入冻结，也未重跑预测。

完整新预测包只在两case/runs/w4_disjoint_service_20261117_e43b2425/W4_K1_DISJOINT/attempts/predict_r01，入口CASE_ARCHIVES2；原current、history、旧科学JSON、manifest及缓存保持。REPORT、service_budgets.csv、APPLICATION_BUDGETS、COMPARISON2、INDEPENDENT_ATTRIBUTION2和verify_results.py是复核入口。最终DELIVERY_MANIFEST及verify_delivery.py --sha256覆盖交付及只读依赖。MEMORY合并保存其他分支发布状态；本次未发布W4，完成后停止。
