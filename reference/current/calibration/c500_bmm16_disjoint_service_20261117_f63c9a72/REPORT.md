# 114小shape：修正为独立、不重叠的384KiB读取服务预算

已按用户纠正重测并完成两项CPU预测/独立重放。**微基准只测独立读取服务，目标跨CTA复用只由原TS缓存模型处理。**

## 对上一轮错误的纠正

上一轮独立微基准错误地保留了B在两个M-CTA之间的复用；冷态目标时长混合了首次DDR读取与复用后的缓存服务。其“去重字节/混合时间=60.235294GB/s”不能当作独立DDR预算，旧逻辑90.352941也不能由该混合测试认证为独立DDR服务。旧科学JSON/样本/manifest原字节保留，预算依据由SUPERSESSION.json及本次重测明确替代，不因旧APE较小而采用旧测量。

## 修正后的服务微基准

| 条件 | 本次实现 |
|---|---|
| 并行配置 | 16CTA，256线程/CTA，grid1×2×8 |
| 单步粒度 | 每CTA A8192B（2×16B/thread）＋B16384B（4×16B/thread） |
| 地址所有权 | A/B各自独立分配，每CTA拥有不重叠区域；无跨CTA或步内重复读取 |
| 字节数 | 请求读取393216B＝唯一读取393216B＝384KiB，无去重折算 |
| 冷态 | 每sample计时外64MiB驱逐，目标计时内只执行单步单遍 |
| 热态 | 同一独立地址负载预热后，目标仍只执行一遍 |
| 其他工作 | 不运行MMA/解码/shared访问/正式barrier；包含必要地址/控制和16CTA共256B辅助checksum写 |

A的原CTA内部步幅保持：每CTA分配16KiB区域但实际读取其中8KiB，未读间隙不计入字节。B改为每CTA独立16KiB，区别于原目标的共享B。ADDRESS_DISJOINTNESS.json用线程枚举证明、verify_results.py用独立行列枚举复核：A共8192个16B向量、B共16384个，均唯一且CTA两两无重叠。宿主机另检查两个活跃A/B分配不重叠。

主测点及确认各500warmup/100原生MCPTI样本；冷态两批P50均4.352us，合并200样本后仍为4.352us。热态初始两批P50=2.816/3.584us，有明显复现差异；在任何目标候选预测前，按固定HOT_REPLICATION_POLICY追加三批，均3.584us；五批全部保留，500样本合并P50=3.584us，没有挑选最快批次。额外两项同会话长流式控制各100样本，本轮正式MCPTI合计900。

| 本次采用预算 | 请求/唯一读取B | 合并样本 | P50 us | 总预算GB/s |
|---|---:|---:|---:|---:|
| DDR冷态服务 | 393216 / 393216 | 200 | 4.352 | 90.352941176 |
| L2热态服务 | 393216 / 393216 | 500 | 3.584 | 109.714285714 |

初始单批HOT=139.636364GB/s保存在SELECTED_BUDGETS.json，仅是测量阶段的初始点值；本次预测使用APPLICATION_BUDGETS.json中的全部批次合并值109.714286GB/s。聚合规则在目标预测前固定，与APE无关。冷热都只用同一393216B分子，不使用目标复用率/命中率或去重倍率。

同会话旧长流式16CTA控制：DDR=145.208617、HOT=269.269279GB/s；历史分别145.169029/269.306518。服务预算依赖并发和搬运粒度，不能把长流式值直接视作这次短读取能力。

AP/原子重叠诊断在同一编译目标函数下确认16活跃AP、16重叠CTA；正式hold=0不执行诊断spin/barrier。它是匹配函数的分布见证，非逐sample SM-ID trace。微核资源按runtime记录，不伪造目标BMM的198寄存器和24KiB SMEM。热态按用户既有决定作为L2建模使用，原L1绕过未认证证据不变；逻辑读取服务预算不冒称硬件事务峰值。

## 目标TS保留真实复用

两项原Program代码/完整snapshot、TileAccess、cache_plan以及完整cache报告与原current逐字节或完整内容一致，见TARGET_CACHE_OWNERSHIP_AUDIT.json。目标B仍按真实batch/K地址在两个M-CTA间复用；未替换为服务微基准的独立B地址，也未删除或重复应用复用。

完整目标两K：TS计L2读取786432B、DDR读取524288B，C写262144B；所以DDR读写总量786432B、L2请求总量1048576B。服务预算不再扣除这些目标流量中的复用。

通过已有Context传**总预算**：max_util=本次服务总Bps/架构原Bps，原oracle随后除active_AP16×residency1。Program、IR、缓存模型/结果、数学/请求量/循环/barrier/资源及其他成本保持，不改TS/架构/default。DDR/L2仍沿用现有Context读写共享预算；本次读取服务没有另行标定C写吞吐。

| case | 长流式预算V1预测us | 修正版预测us | 原正式P50 us | V1 APE | 修正版APE |
|---|---:|---:|---:|---:|---:|
| 114_batched_gemm_s1_d1 | 11.013221 | 17.131727 | 15.872000 | 30.612264% | 7.936785% |
| 114_batched_gemm_s1_d2 | 11.622706 | 17.741211 | 15.616000 | 25.571812% | 13.609189% |

两项MAPE由长流式预算V1的28.092038%变为10.772987%。预算恰与上一轮错误测试的“逻辑口径对照”数值相同，不能反过来说明旧方法正确；本次来源有独立地址、唯一请求和重新采样证据。旧错误预算/模拟保留历史，不自动发布任何候选。

## 冻结、重放与复核

测量输入先于采样冻结；900样本及合并规则全部在目标预测之前封存到MEASUREMENT_OUTPUT_FREEZE。目标两输入整批SHA=539521e2c62e2cd79631beaa95bd7be9b84769cd422547da7b2ef8ff84b9baf9，先冻后两次官方CPU分析及两次实际独立进程重放，五完整科学JSON共10对逐字节相同，输出冻后比较。目标P50仍为既有MCPTI-backed汇总，未采集新GEMM实测。

REPORT、APPLIED_SERVICE_BUDGET.csv（实际合并预算）、service_budget16.csv（初始批次）、POOLED_SERVICE_RESULT、APPLICATION_BUDGETS、COMPARISON2.csv、CASE_ARCHIVES2和TARGET_CACHE_OWNERSHIP_AUDIT为入口。完整新包在各case/runs/bmm16_disjoint_service_20261117_f63c9a72；每case保留源码、Program/IR、全部配置/科学输出、冻结与重放证据。verify_results.py只用CPU复核样本/地址/预算/预测。

所有旧run/科学JSON/manifest保持；当前索引仍11b29ccf3a2dfc969e1bfa8f24b2137fa44b4ada5abbad33b8adcde84db5a92a，未发布current。无目标GPU算子、新目标实测、安装、驱动/时钟修改、reset、删除或模型源码变更。完成后停止。
