"""Explicit source-audited accounting entry. Never calls analyze."""
from ..compiler_frontend.api import audit_evidence
from ..compiler_frontend.compiled_accounting import make_plan
from ..compiler_frontend.compiled_accounting_audit import source_audit,program_audit
from ..program_builder.compiled_accounting import build_accounted
from ..program_builder.api import export
from ..program_builder.contracts import ExportConfig
from .api import check_export

def build_audit_export(bundle,ir,configuration):
 ea=audit_evidence(bundle,ir,ir.alignments)
 if ea.status!='pass':raise ValueError('original independent source audit failed')
 plan=make_plan(bundle,ir);result=build_accounted(ir,configuration,plan);proof=source_audit(bundle,ir,result)
 if proof['status']!='pass':raise ValueError('independent compiled accounting source audit failed: '+str(proof))
 pa=program_audit(ir,result)
 if pa['status']!='pass':raise ValueError('independent whole Program audit failed: '+str(pa))
 exported=export(result.built,ExportConfig());xa=check_export(exported.source,result.built.program)
 if xa['status']!='pass':raise ValueError('export roundtrip failed')
 return plan,result,proof,pa,exported,xa,ea
