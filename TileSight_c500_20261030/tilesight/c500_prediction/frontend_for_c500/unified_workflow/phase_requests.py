"""Explicit calibration candidate entry, with independent phase projection gate."""
from ..program_builder.phase_requests import build_phase_program
from ..program_builder.phase_request_audit import audit_phase_program
from ..program_builder.api import export
from ..program_builder.contracts import ExportConfig
from .api import check_export

def build_audit_export(ir,configuration):
    result=build_phase_program(ir,configuration)
    audit=audit_phase_program(ir,result)
    if audit.status!='pass':raise ValueError('independent phase audit failed: '+repr(audit.diagnostics))
    exported=export(result.built,ExportConfig())
    check=check_export(exported.source,result.built.program)
    if check['status']!='pass':raise ValueError('export roundtrip failed')
    return result,audit,exported,check
