# Ordered multiplicative FP16 prefix contract v1

`m2.ordered_prefix/1`, `compiled-ordered-prefix-frontend/1`,
`independent-ordered-prefix/1`; IR1.3 and fixed cost `c500.m2.fixed/1`.
This is a structural family, never selected by operator/case name.

Support is currently two FP16 rank2 public tensors, FP32 identity one,
one ordered multiplicative accumulator, two real nested tile/prefix serial
domains, 128-wide tile equal to 128 actual threads, full prefix repeated by
every thread, explicit leader output, two collective rounds/tile. Host,
actual configuration, C signature/arrays, LLVM target/version and joint input
hash association remain mandatory. BF16, arbitrary helpers/CFG and data-dependent
prefix paths are not admitted by this rule.

IR explicitly retains global/shared/private moves, typed casts, every prefix
write, prefix/cross-tile carry, native SSA/CFG, leader condition, phase ordering,
logical resources and source hashes. Two original TIR row-bound predicates are
retained as `eliminated` alignment records: unit parallel row index=0 and actual
CTA grid equals row bound prove each true. The independent auditor re-derives
these facts and checks all seven source store phases, indices and casts. A new
source predicate or extra work path is not deleted or generalized.

Actual MACA coordinates are confined to proved full-domain global/shared copy
indices or the single output-leader predicate. Every intermediate signed index
must be in range. Actual C text is parsed to a bounded CPU AST; all 128 threads
execute with one shared byte backing, true barriers, private arrays, casts and
ordered multiplication. First two original tiles cross the carry boundary;
all 256 written outputs and preserved public input are independently checked.
No archived Python/TIR/native binary/runtime is executed. Successful pure C
value receipts may be reused only for exactly identical C bytes and launch/
shared parameters; candidate/source/coordinate/address checks always rerun.

LLVM proof follows every input factor through i64 shared loads, shifts/truncs
and FP16->FP32 intrinsic to its exact 16-bit tile word. Every FP32 multiply has
the exact previous carry and converted source factor; initial/outer phi=1.
All rounded prefix words are traced through RN save/set/restore, conversion,
bitcast/zext/shift/OR packing to exact output shared byte slots. Global load/
store roles, roots and full byte-address coefficients, all native memory work,
helper typed signatures, five-block CFG/leader/termination, fences and complete
native site ownership are checked. Unknown helpers or unmapped work fail closed.

Independent audit reuses public buffer/root/view and typed address checks,
not extraction/build expected values. A separate IR byte-memory execution and
sequential FP32 mathematical reference check carry/writeback/synchronization.
Builder remains IR+explicit config only. No official interface or cost default
is changed; native codec is separately charged once under existing documented
FP32 proxy, not a second math or traffic charge. Barrier participants never
multiply serial rounds. No target latency/APE is read.

This is a closed source/native correspondence plus finite CPU data contract,
not arbitrary C/LLVM, all-input/final-ISA/FTZ or cost-accuracy certification.
Full inputs.pt remain deleted; synthetic references are not recovered original
inputs. New shape/dtype execution remains outside this milestone.
