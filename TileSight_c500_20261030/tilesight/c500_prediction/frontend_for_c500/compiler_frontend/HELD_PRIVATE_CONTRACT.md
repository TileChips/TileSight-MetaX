# Four-phase private / held broadcast maps / 1

This separate structural family admits three public flat buffers, three explicit
TIR local.fragment arrays and actual matching C private arrays. Its source has
exactly four ordered phases: vector input copy, scalar held input copy, typed
private value/store, final private/global copy. Raw source phase order determines
matching, never an operator name/case ID. Each source parallel thread/lane extent,
private index, dtype and CTA-aggregate -> actual per-thread shape is proved.

A lexical static visitor snapshots typed lets at their real statement location.
Names reused in different source parallel scopes cannot overwrite earlier phase
facts. Untyped rebinding, shadowing, unsupported control, serial loops and unknown
allocations/calls fail closed. The IR keeps all actual source private roots and
adds native value views as explicit zero-offset aliases of those roots. This is
neither a second physical allocation nor an extra memory transfer. All four source
phases, native SSA/CFG and counts remain auditable; private aliases/offsets and
lifetimes are independently checked from the source phases, not candidate names.

Complete original spatial-domain source/C/native public-address proof, coordinate
def-use closure and exact issued word coverage reuse the isolated quasi-affine
basic grammar. Actual C may contain a fixed original lane loop and private
conditional selection. Public traffic inside such loops/conditions is rejected
until it has an explicit path/issued multiplicity rule. Unknown helpers/side
effects/selected poison never yield default values. Source private byte reads and
mathematical selects retain their types; native primitive work is owned once under
the unchanged fixed M2 policy, with no additional source/C math charge.

Independent actual C/native byte interpretation is checked against source typed
math with the sixteen finite data sets plus NaN and both infinities. Source inputs
are readonly and original full shapes use lazy byte storage. Candidate IR aliases,
copies, values and output writes are separately executed at original coordinates.
This is bounded ideal-helper evidence, not all-input/FTZ/NaN-payload, final ISA,
physical transaction/occupancy or exact cost certification. No original full input
is recreated, new shape run, old Program used as input, or target latency fitted.
