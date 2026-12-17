"""No archive or frontend imports. Full lowering/export are not implemented."""
from .contracts import *
from ..execution_ir.schema import ExecutionIR
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import StageNotImplemented, ProgramAudit

def build(execution_ir: ExecutionIR, config: BuildConfig) -> BuildResult:
    if not isinstance(execution_ir, ExecutionIR) or not isinstance(config, BuildConfig): raise TypeError("IR and explicit BuildConfig only")
    validate_ir(execution_ir)
    if config.schema != BUILDER_VERSION: raise ValueError("unsupported builder version")
    if config.cost_policy_version == "unbound": raise StageNotImplemented("build")
    from .lowering import lower
    return lower(execution_ir,config)[0]

def audit_program(execution_ir: ExecutionIR, result: BuildResult) -> ProgramAudit:
    if not isinstance(result, BuildResult): raise StageNotImplemented("audit_program")
    from .independent_audit import audit
    return audit(execution_ir,result)

def export(result: BuildResult, config: ExportConfig) -> PythonExport:
    if not isinstance(result, BuildResult): raise StageNotImplemented("export")
    if result.status != "built" or not result.export_source: raise ValueError("no successful current build source")
    if config != ExportConfig(): raise ValueError("unsupported export config")
    import hashlib
    return PythonExport(config.schema,"exported",result.export_source,hashlib.sha256(result.export_source.encode()).hexdigest(),config.fixed_entry,config.variant_entry,())
