# Direct public maps / 1

This isolated rule covers one global typed scalar store with two source parallel
domains (actual threads, per-thread lanes), no TIR private/shared allocation,
serial loop or enclosing condition, on archived TL0.1.13/LLVM19.1.3/xcore1000.
It admits direct global loads, held broadcast words and multiple disjoint views
of one public input. Actual host, public metadata/contiguous flattening, source
configuration, target signatures and complete native core closure are pinned.
Typed lets must be unique, ordered before the store, scoped inside its lane/thread region and unshadowed. Integer annotations require a nonwrapping integer proof; scalar load annotations must match storage exactly. Untyped rebindings, post-store replacements, extra executable statements and unknown block contexts are rejected. A case/operator name never selects mathematical code. Private-array broadcast
variants remain outside this first domain; no output is counted merely extracted.

Canonical IR retains exact source-rank addresses, division/modulo, typed values,
source casts/selects, explicit per-thread input/output word windows and lowered
SSA/CFG. Synthetic private buffers denote logical native vector values, not new
physical allocations. Source C private arrays remain separate source allocations.
Source station counts and locations, actual unique native issued words and billed
bytes are recorded separately. Repeated source/C packing reads may be CSE; their
native word coverage is independently reconciled. A scalar broadcast is loaded
once per thread and reused across lanes, not charged four times.

The independent audit reconstructs source syntax without calling family extract,
model or Builder. Source/C/native public addresses must agree over the entire
actual spatial domain: integer nonoverflow first, then algebraic equality or all
residues of a derived period plus identical proved integer translations. This is
not corner sampling. Singleton coordinates are eliminated only when the actual
launch proves extent one. C coordinates may occur only inside those public
address expressions. Native fixed-point def-use taint over all CFG blocks must
confine every coordinate use to the proved public-address slices. Source/native
cyclic work is rejected, rather than charged as one definition site.

Native public load/store direction, root, typed byte width and complete word
coverage are checked; duplicate issued traffic needs a future explicit rule.
All public/source-private/logical buffers are independently checked for shape,
stride, dtype, root/alias/offset, identity, scope and lifetime. The candidate IR
must have the exact transfer/value/control inventory and domains; native data,
operands/types/CFG and source hashes are compared field by field. Every retained
native primitive has exactly one work owner, under the unchanged fixed M2 cost
policy. Source scalar math and C helper macros are value descriptions, not extra
Compute charges. Addresses/byte flow remain the declared memory-model relation;
physical transactions/cache reuse and final ISA costs are not inferred.

Only after full spatial closure, actual C and native LLVM are interpreted on CPU
with the original full shape represented as lazy byte-addressed storage, sixteen
synthetic data sets and readonly inputs. Source typed math is evaluated through
an independent AST grammar. Candidate IR copies/values/stores run separately at
multiple original coordinates. Unselected poison vector lanes may remain unknown;
selecting a poison/undefined lane fails, never substitutes zero. The isolated
interpreter supports unsigned divide/remainder only inside independently proved
address slices. Original register-family support and origin-witness gate are not
relaxed. Pure packing/aggregate signatures are closed and versioned; independent
header reference and its limits are in rule_references/direct_packing.json.

Finite numerical checks use recognized ideal helper contracts, not all-input,
FTZ, NaN-payload, final ISA, race or exact physical-cost certification. Native
conditional work uses the predeclared acyclic union envelope; original dynamic
activity may be unknown. No original inputs.pt are reconstructed, no new shape
runs, and no target latency/old prediction chooses work, rules, costs or formulas.
