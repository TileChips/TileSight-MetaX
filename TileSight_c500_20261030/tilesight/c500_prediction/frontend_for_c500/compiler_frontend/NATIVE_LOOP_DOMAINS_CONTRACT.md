# Native integer loop domains /1

`prove_loop_domains(NativeFunction) -> LoopReport` is a pure typed CPU API. It
reads no archives, Programs, timings or tensors. Its input is the exact
reachable native SSA/CFG already admitted by the frontend reader/parser. It is
not an operator extractor, evidence-audit pass, prediction or numerical helper
interpreter.

The supported counter is an i32/i64 phi with one constant outside predecessor
and one exact latch recurrence, a literal add/sub step and a direct literal
integer comparison. CFG predecessor correspondence, phi-first placement,
terminator placement, SSA/update/comparison dominance, a single latch exit,
monotone integer intervals, unsigned literal bit patterns and nuw/nsw poison
constraints are checked. The closed-form count is checked against its final
and preceding latch outcomes. Multiple latches, side exits, irreducible cycles,
unreachable blocks, dynamic bounds, nonliteral initialization, overflow or
other unproved recurrences yield explicit Unknown/diagnostics. Unknown is never
replaced by one iteration or zero work.

The report counts body executions **per entered native lane loop**. It keeps
actual entry/path activity Unknown. Block multiplicities are a reachable-path
envelope, not actual executed branch counts. Nested supported regions must be
laminar; unsupported enclosing loops keep their block multiplicity unknown.
No participating-thread, grid, collective-barrier or semantic-FLOP multiplier
is inserted here. General LLVM integer/phi semantics follow the LLVM19 language
reference; this API establishes no MACA classification mask or ISA timing.

Real product FP16 and BF16 S2 archives exercise different backend unrolls:
FP16 induction step4 /four native bodies and BF16 step2 /eight native bodies
both represent sixteen source tile steps. These are actual counter facts, not
operator-name rules. A downstream adapter must independently prove the source
loop/unroll/address relationship and unique instruction ownership. It must
not assume the same factor for another dtype or use static definition sites
as execution counts.

Before these facts can contribute to a case Program, a family still needs full
source/C/native mathematical and memory association, true source loops/carry,
active-lane/leader scopes, explicit shared exchange and barrier round proofs,
exclusive primitive/macro billing, independent evidence and Program audits,
and frozen-input CPU analysis/replay. The counter API alone cannot certify any
of the currently remaining operator cases. In particular, early-break loops
are intentionally unsupported by this exact-counter rule; a separate explicit
upper-bound/work-path contract is required.
