# ExecutionIR 1.0

Typed, versioned, serializable static execution facts; richer than official
Program regions. No reader, numerical interpreter or cost model is included.
`validate_ir` checks types/references/scopes/count domains and structural
contracts. Its PASS is not a certificate of compiler-structure completeness.

MathTypes separates mathematical/storage/LLVM/execution-work/pricing types.
Work separates source sites, per-invocation work, serial/parallel/vector/active
domains, actual executions and billed amounts/rules. Unknown(reason, impact)
is mandatory for unknowns. Provenance layers map to one execution node, not
three additive amounts. Coverage selects macro OR expanded billing.

While/If/Break and phi/carry are preserved even where official Program cannot
express them. The manual test fixtures are contract witnesses, not extracted
case IR, predictions, or proof of original input paths.

Validation policy 1.1 closes collective barrier counting. A barrier needs an
explicit collective scope, nonempty parallel participant domains and
barrier_rounds work. Serial invocation domains and independent parallel_group
counts remain legal. Participant IDs/dimensions/iterators, thread/vector lane
domains and CTA threadIdx dimensions cannot also multiply collective rounds,
including preincorporated domains. Participation cardinality remains in the
participant domain, not an extra collective execution count. A separate
per-thread invocation statistic would require its own unit and explicit
aggregation relation; this patch does not add one or charge it as rounds.

These checks use declared domain identity. They do not prove that arbitrary
constant arithmetic has no hidden pre-multiplied factor; independent compiler
count auditing remains required.
