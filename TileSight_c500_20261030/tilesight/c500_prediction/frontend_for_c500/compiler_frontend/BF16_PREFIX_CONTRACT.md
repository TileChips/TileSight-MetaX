# BF16 ordered prefix support / 1

This isolated family admits two rank-2 BF16 public arrays with actual matching
TIR/MACA/host launch, LLVM19.1.3/xcore1000 and archived TileLang0.1.13 MACA.
One FP32 left-to-right addition (identity zero) or multiplication (identity one),
128 dependent steps per tile, exact row/tile/thread public addresses, all-thread
repeated prefix and explicit private output stores, leader-only BF16 RNE/shared
writeback and two CTA collective rounds per tile are required. All raw source
conditions, mathematical operands, storage roots/aliases/strides, serial and
parallel domains, native five-block CFG and carry/phi are independently checked.
These are structural signatures, never operator/case-name dispatch.

Input BF16 conversion is proved by bit provenance from each exact shared word:
zero low 16 float bits, original high 16. The independent output contract checks
all FP32 prefix sources, `fcmp uno x,0`, canonical NaN bits, bitcast, +32767,
`(raw>>16)&1`, rounding add, high-word extraction and nonoverlapping packing into
every exact shared output slot. It admits no unowned reachable work/helper or
memory instruction. No architecture-specific class-mask assumption is used.

The frontend computes native backward producer slices; the independent audit
instead derives expected ownership from the exact word/RNE proof. They must
agree for every charged non-bitcast site, actual execution dtype, source line,
count and participating domain. FP32 mathematical cast expresses value semantics;
only its attached unique native format work is charged, with the existing fixed
M2 FP32-equivalent scalar-instruction proxy. It is not integer algorithm FLOPs,
BF16 hardware throughput or a new measured capacity. Source site count divided
by 128 lanes, then multiplied by the explicit node lane domain, charges each
native site once; input repeats across all threads, output only the leader.
There is no extra cast or rounding-state-support charge.

Actual archived C is interpreted statically on CPU as 128 cooperating generators
with shared byte memory, the first two original tiles, both barriers and preserved
input. Full-launch address/coordinate closure is proved separately. Independently
executed IR byte paths are compared with a sequential FP32-round reference.
Finite synthetic data and the closed source bit graph do not certify all-input
FTZ, device NaN payload behavior, races, final ISA or exact physical cost. No
original full inputs are reconstructed; no new shape or target runtime executes.
