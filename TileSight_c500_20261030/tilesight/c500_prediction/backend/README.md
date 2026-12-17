# C500 冻结重放与自动校准

使用 `load_frozen` 重放历史输入，使用 `prepare` 准备新预测，两者都交给 `run`。每次重放只需要目录中的 `program_snapshot.json` 和 `configuration.json`。目录可放在交付树之外。保留原文件字节，并确保输入中的文件链接可以解析。无需 GPU、TileLang、TileOPs、项目根目录工具或历史重放脚本。

## 从交付源码目录使用

使用 Python 3.10 或更高版本及仓库声明的 NumPy、SciPy。保留交付目录中的 `tilesight/`、`C500_PREDICTION_DEFAULTS.json` 和 `profiles/`。在交付根目录运行以下代码，或先把交付根目录放在 Python 模块搜索路径首位。

```python
from tilesight.c500_prediction.backend import load_frozen, run

prepared = load_frozen("/path/to/frozen_inputs")
result = run(prepared)
print(result.analysis.input_digest)
for name, launch in result.launches.items():
    print(name, launch["body_us"], launch["total_us"])
```

`result.analysis` 是完整的 TileSight AnalysisResult。调用 `result.analysis.to_snapshot()` 可取得原生快照。未指定目标时 `prediction_field` 和 `prediction_us` 为 None。程序总时间可能包含 launch 之间的间隔。

### 指定取值和来源校验

```python
target = {
    "prediction_field": "core_launch.kernel_body_s",
    "timing_scope": "core",
    "launch_names": ["main_kernel"],  # 改为输入中的实际名称
}
result = run(load_frozen(input_dir, target=target, manifest=manifest))
print(result.prediction_field, result.prediction_us)
```

| prediction_field | timing_scope 简写 | launch_names |
|---|---|---|
| `core_launch.kernel_body_s` | `core` | 唯一核心核 |
| `core_launch.total_s` | `core` | 唯一核心核 |
| `sum_generated_launch.total_s` | `generated` | 按 Program 顺序选取的生成核 |
| `sum_public_device_launch.total_s` | `public_device` | 完整调用的所有 launch，按 Program 顺序 |

也接受上述口径对应的既有正式计时标签。选择目标只影响取值，始终执行完整 Program。求和先逐核转微秒，再用 `math.fsum`。测量值不属于输入。

正式核验的 `manifest` 需要来自独立可信清单的 `program_sha256`、`configuration_sha256` 和布尔值 `has_launch_bandwidth`。最后一项表示配置中是否有该字段，空表也记为 True。可同时提供 `architecture_sha256`、`defaults_sha256`、`microbenchmark_sha256` 核验硬件资料。省略 manifest 仍检查快照往返、架构和配置一致性，但无法鉴别原本缺字段与事后删字段，结果会有诊断提示。

冻结预算的键为活跃 AP 数和每 CTA 线程数，DDR 与 L2 值为无量纲利用率。只有被绑定的核会覆盖这两项。保持原 R7 计划、原驻留上限和启动成本。未知历史证据保留为空。修改有效输入后不得继续使用旧 Prepared。自动决策不会参与冻结恢复。

### 旧命令行兼容

```sh
python -IB tools/replay_c500_frozen.py /path/to/frozen_inputs /path/to/new_output
```

输出目录必须尚不存在。保存 `analysis_result.json`、`prediction.json` 和 `perfetto.json`。兼容字段 `prediction.json.total_us` 仍为整个 Program 总时间，按实际计时口径取值请使用上面的 Python 接口。

## 自动准备

```python
from tilesight.c500_prediction.backend import prepare, run

prepared = prepare(program, facts=facts, options=options, context=context, target=target)
for d in prepared.launch_decisions:
    print(d.name, d.bandwidth_reason, d.r7_reason, d.has_plan, d.launch_reason, d.conflicts)
result = run(prepared)
```

传入未排程的原生 Program 以及独立构建的 Options 和 Context。省略时使用 cache 为 none、启动费为零的 Options 和从 C500 profile 读取利用率的 Context。流量、算术、同步、依赖和已有成本仍须由基础输入完整表达。显式的非零启动费、主机项、已有驻留覆盖、特殊带宽预算与探针受保护。传入既成排程或非 equal_share 模式会报错。历史结果请走 load_frozen。

### facts 的内容和责任

事实提供方负责核实编译、二进制、调用分派、费用协议和原始查询，保留对应的只读材料。示例中的变量取自审计后的数据。所有哈希以 64 位小写十六进制传入。无需在预测机安装 GPU 驱动或导入编译环境。

```python
identity = dict(symbol=symbol, block=[128, 1, 1], mcbin_sha256=binary_digest)
resources = dict(registers_per_thread=registers,
                 static_shared_memory_bytes=static_bytes,
                 dynamic_shared_memory_bytes=dynamic_bytes)
record = dict(
    identity, name=program.launches[0].name, grid=[blocks, 1, 1], kind="generated",
    source_sha256=compiler_record_digest, resources=resources,
    api=dict(identity, resources=resources, sm_count=104, upper=api_ctas_per_ap,
             query_sha256=query_binary_digest, source_sha256=query_source_digest,
             record_sha256=api_record_digest),
    cta_proof=dict(identity, grid=[blocks, 1, 1], method="disjoint_tiles",
                   evidence_sha256=partition_review_digest),
    wait=has_explicit_wait, bandwidth="baseline", residency="baseline", launch_fee="baseline",
)
facts = dict(protocol_sha256=protocol_digest, scope="device", launches=[record])
```

- 每次 launch 按顺序提供 name、kind（generated 或 auxiliary）、grid、block、symbol、source_sha256。坐标以元素数表示，允许省略末尾单位轴。程序元数据含 source、block_xyz 时须一致。其他字段可选。禁止传入时延标签、评分、历史策略或强行指定的预算。
- 资源记录以线程寄存器数和每 CTA 字节数表示。API 上限单位为 CTA/AP。调用方须从同一二进制、符号、block、动态共享内存的可信查询提取并核验值。库检查记录一致性、静态上限和哈希格式。不能仅凭哈希文本鉴别外部记录真伪。
- cta_proof 的 disjoint_tiles 需要输出所有权分区、输入别名和同步关系的正向审查。已知跨 CTA 依赖用 cross_cta_dependency。缺少证明就省略。wait 的 true、false、null 表示已知有、已知无、待核实。它只影响正式策略的风险提示。
- bandwidth、residency、launch_fee 分别标记费用归属。baseline 只用于经审核允许替换的基线，locked 表示显式约束，省略等同 unknown。仅看到利用率 1、驻留 1 或启动 0 无法证明是基线。scope 取 device、body 或 unknown。设备活动未计同一开销才能申请 R8，所有 launch 必须一致。目标字段负责取值。
- 对于原始材料无法证实的决策，查阅每核的 reason、unchecked_limits、conflicts、assumptions 和 diagnostics。r7_eligible 是逐核判定，has_plan 为实际全局选择。上限一的计划不发生多 CTA 交错。静态上限无法独立授权 R7。各核使用各自的有效 Context 准备计划，改变成本或任一事实都要从原始未排程输入重新 prepare。
- Direction 2 只接受认证精确键，限单 CTA 静态分派、满波计价及已验证的 AP 映射。profile 中读吞吐与热 L2 为代理，适用域外推需单列。R8 采用 profiles/r8_constant.json，减去原探针写服务的 2.5590829749474158 微秒每核一次。两个独立 profile 均校验审核时的 SHA256。两条准备路径共享 run，完整程序每次只正式分析一次。

更多可执行的 CPU 例子见 [test_prepare.py](../../../tests/c500_prediction/backend/test_prepare.py)，其中合成证据仅用于接口与边界测试。

## c500-auto/2 的单输出流

原有 52 个 Direction 2 键优先。新表 `profiles/bandwidth_stream.json` 只补十个精确键，分别是 128 线程的 1、2、5、6、10、47、69 AP，256 线程的 1 AP，512 线程的 18 AP 和 544 线程的 17 AP。单独调用旧版 `load_bandwidth_table()` 仍只返回原表。冻结重放完全沿用输入的逐核绑定。

自动应用新表需要该核的 `bandwidth="baseline"` 以及由调用方核实的同一编译产物证据。示例中 `binary_sha` 和 `proof_sha` 为调用方核对后的 64 位十六进制 SHA256。

```python
launch_fact["stream"] = {
    "pattern": "nonvolatile_single_vector16_output",
    "symbol": launch_fact["symbol"],
    "mcbin_sha256": binary_sha,
    "evidence_sha256": proof_sha,
}
```

证据应覆盖实际 MACA 和 LLVM、输出端口、地址及分派。仅适用非 volatile、单个连续输出流、主路径每线程 16 字节向量写，允许同一输出的标量尾部。多输出、跨线程共享事务不明或地址未核实的情况省略该字段。此接口和 occupancy 一样，由调用方核实证据内容，库校验身份和可执行条件。省略字段可继续使用原策略。若声明与程序不符，应修正输入并重新 prepare。

仅处理无显式预算的静态单波、无 R7 计划、cache 为 none、冷逻辑量与 DDR 和 L2 请求一致的固定循环。工作组按该组 CTA 数和实绑定循环次数加权。令 R、W 为该核全体 CTA 的读、写字节，限 1 ≤ R/W ≤ 8。在相同 AP、线程、存储层内使用 1、2、3、4、8 读对 1 写的实测总 GB/s。中间比例按读占比 R/(R+W) 线性插值秒/字节，换算为设备 B/s，再除以同层峰值。热 L2 为代理值。只设置一次原有逐核 Context，R8 和总时长口径保持不变。可通过 `bandwidth_reason` 的 `measured_stream`、`stream_unverified`、`unsupported_traffic` 及逐核证据和假设检查选择。模型把混合预算应用到该核每个访存站点，不能推断实际缓存命中率或独立读写队列。

单输出的 6 读 1 写留出验证通过，多输出的 3 读 2 写有显著偏差。跨布局、非连续读和尾部近似仍可能使精度下降。执行端没有 GPU、项目外脚本或样本时延依赖。边界和参数消费例子见 [test_stream.py](../../../tests/c500_prediction/backend/test_stream.py)。

## 有机器码证据的计算定价

输入没有 `compute` 时沿用 `c500-auto/2`，也无需读取计算价格表。提供可选的逐 launch 证据时使用 `c500-auto/3.1`。同一 Program 允许只有部分节点有证据。接口与冻结路径不变。

以下例子假定上游已经核验了一个 128 线程的 FP32 FMA 节点。机器码每线程有 32 次 FMA，四条互相独立的等长递推链。工作量为 4096 次 FMA。示例数字必须按实际编译证据替换。

```python
from tilesight.modeling.program.snapshot import launch_workload_digest
from tilesight.c500_prediction.backend import prepare, run

launch = program.launches[0]
row = facts["launches"][0]
row["compute"] = {
    "owner": "baseline",
    "symbol": row["symbol"],
    "mcbin_sha256": row["mcbin_sha256"],
    "workload_sha256": launch_workload_digest(launch),
    "evidence_sha256": verified_instruction_record_sha256,
    "sites": [{
        "path": "k/repeat/math",
        "opcode": "FMA_F32",
        "pattern": "uniform_register_chains",
        "active_threads": 128,
        "chains": 4,
        "steps": 8,
    }],
}
p = prepare(program, facts=facts, context=context, options=options)
result = run(p)
print(p.provenance["compute"]["sites"])
```

证据提供方须核验同源机器码、符号、指令区间与节点一一对应、没有隐藏的融合或掩码、链间寄存器依赖、实际参与的线程和正常数值范围。证据哈希标识已审计记录。运行库只检查输入一致性，无法认证调用方声明的真伪。节点计数、算子名、源码中的循环和 LLVM 算术行都不能单独证明链深。不得把复合吞吐、已经计价的转换或跨节点依赖作为额外指令重复传入。

- `profiles/compute_fp32.json` 锁定 C500 默认时钟和五种原生 FP32 指令的独立实测斜率。ADD_F32、MUL_F32、FMA_F32 映射到 cuda 的 add、mul、fma。RCP_F32、RSQ_F32 映射到 sfu 的 rcp、rsqrt。没有采用一般除法、开方、FMAC 或带常数的变体。
- 仅支持明确属于基础成本的同质完整 warp，线程数 64、128、256、512，链数 1、2、4、8，每线程总指令数 16 至 64。中间长度是稳态线性估计。混合工作、部分活跃、流水、已有 Timing 或显式延迟、调用方配置的对应容量、SM 时钟、利用率、驻留覆盖和匹配延迟表保留原价。格式错误、重复节点、二进制或工作量冲突直接报错。
- 以 K 表示每线程指令数，W 为独立链数，U 为 CTA 内 warp 数。共享服务按 K × U × 每 warp 服务周期计。CTA 完成取共享服务、K × 同 warp 有效发射间隔与 K/W × 串行有效周期的最大值。各项除以时钟转为秒。有效斜率不能解释为任意单条指令的硬件固定延迟。
- 仅在新 Program 副本替换目标节点的 `Timing`，不改工作量和依赖，不再叠加基础吞吐或延迟。R7 使用这组成本生成新排程。只让共享资源占用服务时间。每次改变证据或配置都从基础 Program 再次调用 `prepare`。执行后按站点校验所有原生成本组，`latency_extra_s` 为零时仍可能存在完成和服务之差。
- `reason == "measured"` 表示采用实测斜率，其余原因说明回退。原始计价、排程和预测都不需要 GPU。完整类别的风险保留在证据和报告中。短循环、访存等待、指令交织和跨引擎重叠均可能产生额外偏差。尤其注意满并发 FMA 下可能低估。已验证的独立实现属于受控寄存器计算，历史 198 项不自动补写证明。

见 [test_compute.py](../../../tests/c500_prediction/backend/test_compute.py) 中组合路径、锁定成本及失效测试。


### 两段单链的资源竞争

一个 launch 恰有两个定价成功的单链节点，分别为 FP32 算术和上述原生特殊函数，且位于同一循环的连续串行体时，采用 `c500-fp32-shared/1`。其余只允许循环外无显式 Timing 的 ldst 搬运。各节点在 `c500_fp32_issue` 上各保留一次自身服务时间，原始引擎保存在 `engine`，完成延迟不变。这个约束描述交错执行时的实测争用，不推断两者共用同一条物理流水线。观察证据覆盖两个方向的连续片段，不能推广到复合函数、不同精度或任意算术指令。

节点不完整、多条链、循环中有额外操作、不同上下文或显式限制共享资源利用率时保留逐引擎计价。调用方直接提供的 Timing、吞吐或匹配延迟优先。上述约束随输入指纹和 R7 排程一起重新生成。

## 显式 RN 保护序列与混合工作（可选 c500-auto/3.2）

公共方法仍为 `load_frozen`、`prepare`、`run`。归档重放不应用新策略。自动准备时，在已通过来源审核的逐核事实中提供 `rounding` 才评估这一路径。不提供时保持 /2 或 /3.1。一个 launch 只提交一种计算证明。支持多 launch，逐核决策。离线证据供应方负责保存机器码、编译参数、静态控制流、循环、工作量与模式控制费用归属。不能凭 Op 名或 `convert` 字样生成证明。

下面示意如何在已有可信事实中增加一段转换证明。变量 `record` 是供应方已确认身份和作用域的记录，覆盖该 launch 的单个计算段。摘要按原样传递，不能用当前输入重新计算后冒充旧审核记录。

```python
fact["rounding"] = dict(
    owner="baseline", symbol=record["symbol"],
    mcbin_sha256=record["mcbin_sha256"],
    workload_sha256=record["workload_sha256"],
    evidence_sha256=record["evidence_sha256"],
    path=record["path"], support_path=None,
    pattern="single_op_rn_guards", active_threads=128,
    unrolled=1, per_lane={"convert": 32}, ordinary_fp32={},
)
prediction = run(prepare(program, facts=facts, context=context, options=options, target=target))
prices = prediction.prepared.provenance["rounding"]["sites"]
```

- 每次只保护一条算术或收窄指令。2049 的 ADD、减法形态的加法、MUL、FMA 对应 `ieee_add`、`ieee_mul`、`ieee_fmaf`。2177 的 FP32 转 FP16 对应 `convert` 或 `native_convert`。每次必须保存模式、设置 RN、执行、恢复。排除复合除法、未知分支、非正常值特殊路径。一个字段表示每次执行该站点时每活跃线程的标量工作量。`unrolled` 是机器码展开的站点执行次数，仅用于核验连续段长度。TS 保留原循环。
- 只接受一个均匀组、静态分派、无流水、64/128/256/512 线程、全线程参与，另有 128 线程中仅一个线程执行转换的实测域。收窄每线程每段 8 至 128 次，FP32 每种 16 至 32 次。未测中间长度按稳态推算。超过一波时需要 R7 或可信 API 确认上限一。调用方显式计价、锁定归属或域外输入保留原值。身份或工作矛盾报错。
- `native_convert` 必须在同站点含每次一读两写模式寄存器。若 `convert` 另有独占的 `fp16_round_pack_csr`，将 `support_path` 指向该代理，扣除三条控制工作后保留打包服务。若代理分属多个站点、重复或无法确定归属，不得提交单站点证明。
- `ordinary_fp32` 为同一段机器码中可确证未受保护的普通 add、mul、fma 发射数，按每次站点每线程计。只填确证的子集，无法归属时传空字典。禁止将融合后的乘和加分别申报。原生 GenericOracle 为其余工作计价。新服务取保护序列服务加剩余服务，再扣去有独立混排证据的重叠量。每次保护最多重叠两条普通算术，转换最多一条，按每 warp 每条一个周期，受剩余服务限制。地址与打包代理不给重叠抵扣。
- 每次执行的完成时间取共享服务与 44 个标称周期乘保护序列次数的较大值。44 是测得的连续发射下界，不能解释为任意计算的固定延迟。该项只阻塞本 CTA。定价先于 R7 排程，若排程回退则重新检查准入。run 复核每个成本组实际消费的服务和完成时间。定价、原服务、残余、抵扣、原因与证据摘要在 provenance 中。
- 适用限制包括保护段中的额外依赖、未建模的混合访存、嵌套掩码及高并发的往返转换。该模型没有验证所有组合都优于单改完成延迟。固定旧排程可用于归因，不能复用作新排程。参数、单位与原始证据摘要见 `profiles/compute_rounding.json`。

### `c500-auto/3.3` 的可选竞争证据

接口继续使用 `load_frozen`、`prepare`、`run`。冻结重放恢复既有输入。只在有新证据的自动准备路径启用新版本。不提供 `contention` 时保持 /2、/3.1、/3.2 的行为。准备顺序为原有准入、舍入、带宽选择、竞争计价、R7 重新排程。排程回退时从未定价输入重新检查域。禁止将已准备的 Program 与旧排程或新费用拼接。

每个受影响的 launch 由可信离线供应方提供以下字典。`workload_sha256` 由 `tilesight.modeling.program.snapshot.launch_workload_digest` 计算。供应方须核对同源二进制、编译后指令、掩码、动态次数、地址及站点映射。库只校验绑定关系和适用条件，不能从摘要验证指令本身。禁止从算子名推测形态。下例展示一个逐字节读取站点。

```python
fact["contention"] = {
    "symbol": fact["symbol"],
    "mcbin_sha256": fact["mcbin_sha256"],
    "workload_sha256": launch_workload_digest(launch),
    "evidence_sha256": evidence_sha256,
    "sites": [
        dict(path=load_path, owner="baseline", active_threads=launch.threads,
             pattern="byte_load", stride_bytes=32, aligned=True, disjoint=True)
    ],
}
p = prepare(program, facts=facts, options=options, context=context, target=target)
result = run(p)
report = p.provenance["contention"]["sites"]
```

只接管 owner 为 baseline 的完整同构站点。保留 locked、unknown 和显式价格。单核可同时申报不同站点的 rounding 和 contention，禁止重复路径或同核叠加 /3.1 的 compute。完整参数和证据摘要见 `profiles/contention.json`。每组费用由 run 核对，未启用的原因见逐站点 reason。

|pattern|其他字段与证明|原生引擎消费|
|---|---|---|
|roundtrip|arithmetic 为 add、mul 或 fma，chains 为 4 或 8，instructions 为每线程 16、24、32。每步恰好一次普通 FP32 算术、一次独立 RN 保护收窄和一次升精度，等长链、正常数、全掩码。64、128、256、512 线程。|整段替换。每步 CTA 周期数乘 instructions 除以 1.125 GHz，Timing 完成和 CUDA 服务分别传入。排除额外打包、终端收窄、显式代理工作。|
|bperm|integer 为 u32 或 i32，stages 为 3 或 5。256 或 512 线程，宽 32 的连续 XOR 蝶形整数最大值。内层循环只含一个 shuffle、shift、integer_max 站点。每级均有 SM_BPERM_B32 及同掩码 MAX。|每级计价。独立 c500_bperm 服务与保留的非 Shuffle CUDA 服务取最大完成界。尚未验证与共享内存端口的耦合，排除融合 Shfl 和跨级 carry。|
|byte_load|stride_bytes 为 16、32 或 64，aligned 和 disjoint 为真。每线程 4 次 16 B，编译为 64 条 LDG_U8。块内 64 B 对齐窗口每 warp 每指令覆盖数等于所报步长数值。线程 256 或 512，312 至 1664 CTA。|只调整 Context 逐次 L2 读请求等效服务量。逻辑 payload、寄存器端口、DDR 流量和现有峰值不变。等效请求量不代表实测物理字节。|
|uniform_pair|两条连续的独立 FP32 广播流，contiguous 为真。每行 128 步，128 线程。首遍 lane_streams 为 1，另读一条连续逐线程流，unroll 8 或 16。可再申报一次 lane_streams 为 0、unroll 为 16 的回读。核验 LDU_B256，每 8 步每流每 warp 一次。416 至 4368 CTA，需已采用 R7 且同源 API 和计划均至少 3。|每流每步 DDR 摊 4 B，L2 摊每 warp 4 B，保留逐线程流与寄存器交付。回读再计一次，未假定跨遍或跨块命中。|

两种读取策略皆要求 `cache="none"`、完整波计价、原有全量冷读假设、无命中率或特殊预算、bandwidth 为 baseline。专用策略只写入有效配置，原始输入保持原样。详细消融和未解决项见实验归档 `c500_phase3_contention_20261213_v1`。库运行时无需访问该归档或 GPU。
