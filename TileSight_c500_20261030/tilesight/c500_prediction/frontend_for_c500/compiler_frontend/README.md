# V1 M0 static evidence boundary

`read_evidence(EvidenceRef) -> EvidenceBundle` is implemented. Explicit trusted
manifest SHA pins, archive/allowed roots, mapping controls and requested payload
roles are required. See `evidence.py`, `reader.py`, `policy.py` and
`input_matrix.json` for the executable boundary. One selected compile/JIT
instance per bundle; multiple kernels within that module are allowed.

`select_launch` validates archived overlay identities/selection/binding positions.
It is not an independent host/LLVM semantic parser. Without an overlay a unique
archived symbol association yields partial binding status.

`RuleRegistry` implements auditable structural matching, ambiguity and unsupported
results. `load_contract_catalog()` loads evidence-linked **contract_only**
descriptions. No production extractor is registered. `extract` and
`audit_evidence` explicitly raise `StageNotImplemented`.

Archived Python/TIR is data. No imports/exec/pickle/dlopen of archived artifacts.
The reader never opens target result/sample/latency payloads. It does not accept
old Programs or predictions as execution input. Mixed JSON is projected through
nested whitelists; container SHA receipts remain provenance, separate from the
execution evidence projection.

CPU tests: from project root, run with PYTHONDONTWRITEBYTECODE=1 through
`deploy/c500_20261025/run-python`, passing
`TileSight_c500_20261030/tests/c500_prediction/v1/run_cpu_tests.py --output <new M0 run directory>`.

M0 repair policy 1.1 (serialized EvidenceBundle/IR/Audit schemas stay 1.0):
requested source and binary must jointly match one compile record. Reused
source or binary hashes are allowed if the joint record is unique. The selected
record index is recorded in COMPILE_INSTANCE_LINK; no common record, duplicate
common instances or missing pairing evidence produce COMPILE_ASSOCIATION/error.

Logical names and fully resolved physical objects both pass the role/forbidden
payload policy before bytes or payload hashes are read. This also applies to
symlinked controls. Mapping, relocation and symlinks may preserve legal roles;
there is no implicit arbitrary-rename exception.
