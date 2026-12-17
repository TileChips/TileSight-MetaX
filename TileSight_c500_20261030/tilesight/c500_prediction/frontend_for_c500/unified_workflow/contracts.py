"""Versioned stage and independent review reports. No execution orchestrator."""
from dataclasses import dataclass
from ..execution_ir.schema import SourceRef, Diagnostic

AUDIT_VERSION = "ts-c500.audit/1.0"
AUDIT_VALIDATION_REVISION = "ts-c500.audit-validation/1.2"
STAGES = ("read_evidence", "extract", "audit_evidence", "build", "audit_program", "export", "audit_export")
STATUSES = ("pass", "failed", "partial", "unsupported", "not_implemented", "not_run", "blocked")

class StageNotImplemented(NotImplementedError):
    def __init__(self, stage):
        self.stage = stage; self.status = "not_implemented"
        super().__init__(stage + ": M0 contract only; algorithm not implemented")

@dataclass(frozen=True)
class AuditLine:
    id: str
    sources: tuple[SourceRef, ...]
    target_symbol: str
    domain: str
    fact_kind: str
    ir_nodes: tuple[str, ...]
    macro_or_optimization: str | None
    method: str
    status: str
    gap: str

@dataclass(frozen=True)
class EvidenceAudit:
    schema: str
    status: str
    auditor_version: str
    independence: str
    lines: tuple[AuditLine, ...]
    diagnostics: tuple[Diagnostic, ...]
    semantic_coverage: str

@dataclass(frozen=True)
class ProgramAudit:
    schema: str
    status: str
    auditor_version: str
    checks: tuple[tuple[str, str], ...]
    diagnostics: tuple[Diagnostic, ...]
    semantic_coverage: str

@dataclass(frozen=True)
class StageReceipt:
    schema: str
    stage: str
    status: str
    input_sha256: str
    version: str
    diagnostics: tuple[Diagnostic, ...]


def validate_audit(audit):
    if audit.schema not in {AUDIT_VERSION, "ts-c500.evidence-audit/2"} or audit.status not in STATUSES: raise ValueError("audit version/status")
    if not audit.auditor_version or not audit.independence: raise ValueError("independent audit identity required")
    # Active conflict diagnostics have no implicit "resolved" flag in schema
    # 1.0. They, like errors, prohibit pass. Resolved history belongs in evidence
    # relations; info/warning may coexist with pass only if coverage is complete.
    for diagnostic in audit.diagnostics:
        if diagnostic.severity not in {"info", "warning", "error", "conflict"}: raise ValueError("audit diagnostic severity")
        tokens = diagnostic.code.upper().split("_")
        unresolved = "CONFLICT" in tokens or diagnostic.code.upper().startswith("UNRESOLVED_")
        if audit.status == "pass" and (diagnostic.severity in {"error", "conflict"} or unresolved):
            raise ValueError("audit pass conflicts with active error/conflict diagnostic: " + diagnostic.code)
    allowed = {"mapped", "macro_covered", "proved_optimization", "excluded", "unknown", "conflict", "unsupported"}
    for line in audit.lines:
        if not line.sources or not line.method or not line.target_symbol or not line.fact_kind: raise ValueError("audit line missing evidence/method/scope")
        if line.status not in allowed: raise ValueError("coverage status")
        if line.status == "mapped" and not line.ir_nodes: raise ValueError("mapped fact needs IR nodes")
        if line.status in {"macro_covered", "proved_optimization"} and not line.macro_or_optimization: raise ValueError("coverage needs explicit relation")
        if line.status in {"excluded", "unknown", "conflict", "unsupported"} and not line.gap: raise ValueError("coverage needs exclusion/gap reason")
    if audit.status == "pass" and (not audit.lines or any(x.status in {"unknown", "conflict", "unsupported"} for x in audit.lines)):
        raise ValueError("cannot certify missing/unresolved fact coverage")
    return audit
