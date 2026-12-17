# Shared family API (new reduction_v2 only)
Each family owns family_prod.py / family_scan.py / family_arg.py.
`def extract(base: Path) -> dict`: read base/source/evidence/{compilation/compile_00/compile_input.maca,compilation/jit_00/tir.py,actual_configuration.json,inputs.json}; base/source/ir/compile_00/kernel.ll. No result/samples/current prediction duration reads.
`def build(base: Path) -> (Program, dict)`: use Emitter(facts,case), return e.program(), info (facts, node_mapping, work_audit, limitations and family facts). Common module created by root.
Required facts: `case`, `family`, `threads`, `grid` {'bx': actual_x,'by': actual_y,'bz':actual_z}, plus native domains, dtype, dimensions. Derive case from base/admission_review.json or base/source/case_identity.json.
Emitter:
- e.reg(name,shape,dtype,carried=True) -> actual thread-private allocation expressed full-CTA shape (threads, per-thread-elements), or explicit active subsets; no generic dependency tokens.
- e.shared(name,shape,dtype) -> actual physical shared layout; buffers can be padded.
- e.global_(name,shape,dtype) -> metadata real global TensorRef
- e.compute(name, work=[(op_class,dtype,count)], reads=[], writes=[], category='alu'|'dependent_alu'|'convert'|'shuffle'|'control'|'packing', metadata={}) -> official Compute; counts per execution, enclosing Loop applies once. semantic FLOPs only floating add/sub/mul; convert normalization fp32, math separately execution metadata. shuffle uses category shuffle, op_class shuffle positive proxy as 1 SIMD exchange round, no CTA Sync; count threads is issue work, not serial depth.
- e.move(name,src,dst,nbytes,metadata={}) -> official movement endpoints via audited contract normalization. Real shared/register/global source/dest, logical issued bytes; src/dst objects. Allows broadcast/gather unequal shapes only with recorded mapping; no virtual global input.
- e.barrier(name,metadata={}) -> official CTA Sync(kind barrier)
- with e.loop(name,trips): ... -> actual serial loop. Use distinct IDs and model source loop/order; unroll fixed short native stage sequences if need variable-dependent metadata, no need enumerate huge j loop.
- e.program() -> official Program normalized then validated snapshot roundtrip. info contains e.mapping, e.allocations etc. Preserve source side control flow/early-break in separate facts. For data-dependent early exits without original full inputs, use explicit full-bound model path and record unknown actual path; never pretend exact dynamic counts or fit trip count to observed latency. Main independent review will validate helper-generated loop domains/endpoints/counts separately.
No existing module/baseline modifications. Root owns common.py, policy.py, worker/workflow/audit integration. Family may create own selftest file or static fixtures new files only. Communicate desired helper changes to root.
