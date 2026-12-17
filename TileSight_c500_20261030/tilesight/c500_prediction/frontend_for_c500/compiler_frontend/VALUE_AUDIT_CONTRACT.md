# Compiled value audit, M2 R1/R2

Version: `independent-register-memory-native/3`,
`ts-c500.cross-layer-values/2`, `m2.register_copy_value/3`.
The builder and fixed cost policy are unchanged. These rules never read target
latency, old prediction, APE or case-name algorithm dispatch.

## Roots and storage

Every admitted TIR allocation, actual C private array, and frozen public backing
has an independently derived space, shape, stride, storage type, scope, identity,
alias, offset and logical lifetime. Distinct host/TIR formal handles and actual C
const/restrict declarations establish input/output roots in this closed domain.
Outputs are checked as roots as well as inputs. Only frozen wrapper flatten or
same-width boolean byte views may add input aliases here. M1 logical staging,
SSA tokens and true allreduce shared reuse have separate source-derived contracts;
the existing macro audits still check their phase order and source/native graph.
An arbitrary extra allocation is a gap, not an implicitly valid workspace.

The IR byte-memory path snapshots independent public input roots before execution
and checks preservation afterwards. The compiled-value check separately forbids
all writes to const inputs. Its output starts undefined and all output bytes must
be written. It does not read through an erroneous candidate output alias to
invent the expected root.

## Three-source value correspondence

`native_value_audit` receives independently parsed TIR source math, never candidate
IR math or extractor/build results. The existing TIR-to-IR exact typed tree audit
remains. Actual MACA is tokenized into a closed C++ statement/expression grammar,
with independent byte memory, typed casts, scalar/vector fields and packed views.
Actual reachable LLVM is interpreted as typed SSA, CFG, phi and byte loads/stores.
Every reachable helper/opcode and every C branch is statically checked for support,
even when a bounded value probe does not take that branch. Unknown syntax,
undefined values, unproved target helpers, incomplete stores and conflicts block
build/freeze/analyze. No archived Python/TIR/C++/LLVM is exec/eval/JIT compiled.

## Independent spatial closure (R2-SPATIAL)

`ts-c500.register-spatial-closure/1` is a mandatory independent source gate,
computed before any numerical witness. The actual recorded launch must agree
with TIR/MACA and be one inlined 1D register-copy core. The complete ranges are
threadIdx.x=0..block_x-1 and blockIdx.x=0..grid_x-1, not sampled endpoints.

1. TIR scalar aliases are expanded. Every private source load/store index is
   independently proved to be thread*lanes+lane, with the declared full extents;
   spatial values cannot occur in mathematical predicates/values outside this
   normalized index relation.
2. Actual C is a closed translation unit: identical prototype/definition,
   known includes/unroll pragmas, matching public pointer element types and
   bound value symbols. Extra helper/global/preprocessor rebinding is unsupported.
   Every coordinate syntax reference in every branch must be inside an
   unconditional top-level public/private vector-copy pointer endpoint. Each
   endpoint's root, width and nonwrapping integer affine formula is proved
   equal to the TIR thread/CTA window. Private indices, mathematical operands,
   conditions, output selections, loop bounds or coordinate aliases outside
   those inline endpoints are rejected as unproved, even when they evaluate
   to the right value at the origin or could in principle be optimized away.
3. LLVM coordinate SSA is propagated to a fixed point over every basic block.
   Every public load/store pointer is independently proved to address the same
   root and byte window, including each native lane displacement. Integer
   casts/shifts must not truncate/wrap in the actual launch range. OR is treated
   as addition only with a full-domain disjoint-bit proof. Spatial SSA may only
   feed these proved address slices. Store data (including private spills),
   predicates/branches, local addresses and other value/work uses are rejected.
   Loads obtain normalized arbitrary input values only after checking their
   addresses; storing a coordinate cannot evade the check via a later load.

Within these closed pure-helper contracts, the private mathematical/control
program is therefore independent of thread/CTA coordinates after renaming the
proved input windows. The origin numeric witness explicitly represents this
normalized program; its zero coordinates are not evidence of invariance. The
original 16 data probes and all real lanes remain unchanged. This theorem is
about spatial dependence, not equivalence on all input data or final hardware
SFU/FTZ behavior. Unknown coordinate axes, aliases, pointer CFG, integer wrapping
or preprocessing require independent rules and fail closed here. No compile-input
or case SHA/name whitelist is used to admit the source.

M1 scan/arg/matrix have cooperative and genuinely coordinate-dependent behavior.
They remain under their independently checked limited source/macro/byte-memory
contracts; this register invariance rule is neither applied to them nor used as
a generic exception for unknown register behavior. The per-case independent
`spatial_value_domain` and `cross_layer_values.static_spatial` receipts, also in
`value_correspondence.json`, include the full domains, C syntax sites, normalized
public memory sites and admitted LLVM address SSA.

The finite probe set is `(-2,-1,-.75,-.25,-0,+0,.125,.25,.5,.875,1,1.25,2,3,4,6)`.
Operands and actual lanes receive different rotations; byte boolean inputs take
both 0 and 1. Source mathematical results, actual C outputs and actual LLVM outputs
must agree exactly numerically under the declared ideal helper contracts. No
observed-output tolerance is selected. IEEE signed-zero/NaN payload equality is
not generally claimed; ReLU retains its separate full 65,536-code FP16/BF16 gate.
The new probes are constructed audit data, never restored historical inputs.pt.

This is a finite, independent mathematical correspondence check plus closed
structural lowering rules. It is **not** an all-input equivalence proof, final ISA
emulator, hardware SFU/FTZ/rounding accuracy certification, race proof or original
input path reconstruction. Large-angle trig/other untaken data paths remain
outside the numeric probe scope. Full-domain addresses, lane/thread bijection,
private/public allocation facts and unique native work are separately audited.

## Lowering, precision and work ownership

Packed codecs use byte reinterpretation and RN storage conversions; FP32 helpers
use ideal documented math. Ordinary LLVM fadd/fsub/fmul, conditions, casts,
packing, vector operations and CSE are evaluated in their actual dataflow, not by
comparing op-name inventories. CSR state is opaque and cannot enter arithmetic.

`llvm19.xcore1000.expf.closed/1` recognizes only the full archived compiler's expf
range-reduction graph: identical input SSA, shared trunc/exponent SSA, fneg,
exp2, three FMAs, target clamp and expadd; it verifies every typed edge and all
constants (split log2(e), clamp scale/.5, 252/-126). Its rule maps that closed
helper lowering to ideal expf. It does **not** define arbitrary clamp/expadd ISA
semantics. Changed constants, duplicated/rebound operands, different conversions
or a target clamp outside that complete macro are unsupported. The exact graph
and covered SSA IDs are recorded in each independent audit. The source basis is
the admitted actual MACA expf call and matching binary/LLVM compile/extraction
chain for this pinned compiler, not a target-time fit or a guessed op-name map.

An unproved `llvm.mxc.kindof.f32.i32` is deliberately unsupported. Four original
Sqrt candidates use it and need a separately reviewed classification/lowering
contract. No class-bit assignment is inferred from its name to keep a count of
165. Existing unknown gaps are not turned into cost-zero operations.

No value interpreter adds work charges. The existing independent primitive ledger
owns native work once, including CSE and vectors. Source math, staging tokens and
closed-helper value checks are not second Compute charges. M1 prefix/argmax/MMA
continue to use their limited, source/ABI/header/SSA macro audits and cooperative
memory references; they are not generalized by this repair.

TIR空间证明同时检查整个函数的statement envelope：仅四launch binding、两个private parallel维度、root sblock、allocation/transparent let和copy/value语句。包围If/While/Break、额外serial/conditional工作路径或未知执行语句均不属于register规则，不能因为唯一store的值表达式正确而忽略其执行条件。a01独立发现的fresh pinned enclosing-thread-condition反例及停止记录保留于本轮交付；最终修复使用新a03/source revision，a02回退漏检的失败材料同样保留。

M2 register不支持结构可能回退M1 Add，因此独立审核器independent-static-cpu/3的scalar Add分支也必须执行相同空间闭合门禁；不能因frontend切换绕过TIR控制检查。scan/arg/matrix三个协作分支不调用此不变性证明，保持各自合同。
