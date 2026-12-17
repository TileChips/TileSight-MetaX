# Audit status validation policy 1.1

The serialized audit schema remains ts-c500.audit/1.0. validate_audit forbids
pass when any active diagnostic has severity error/conflict, a CONFLICT code
token, or an UNRESOLVED_ code prefix. These diagnostic codes cannot be made
nonblocking by lowering severity. The schema has no resolved flag: resolved
history belongs in evidence/mapping relations rather than active conflicts.

Complete fact coverage may pass with nonblocking info/warning diagnostics.
Unknown/conflict/unsupported coverage cannot pass even with only warnings.
partial/blocked/failed may retain errors/conflicts so their evidence is not
lost. Unknown severity spellings are invalid. This validates report consistency;
it is not the unimplemented independent semantic audit algorithm.
