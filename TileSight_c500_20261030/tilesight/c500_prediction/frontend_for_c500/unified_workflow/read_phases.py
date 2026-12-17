"""Fresh source audit -> immutable-window projection -> official Builder/export."""
from ..compiler_frontend.api import audit_evidence
from ..compiler_frontend.read_phases import facts
from ..compiler_frontend.read_phase_audit import audit
from ..program_builder.read_phases import project
from ..program_builder.api import build,audit_program,export
from ..program_builder.contracts import ExportConfig
from .api import check_export

def build_audit_export(bundle,ir,config):
 source=audit_evidence(bundle,ir,ir.alignments)
 if source.status!='pass':raise ValueError('original source/value audit failed')
 plan=facts(bundle,ir);view=project(ir,plan);proof=audit(bundle,ir,view,plan)
 if proof['status']!='pass':raise ValueError('independent read-phase audit failed: '+str(proof.get('error')))
 built=build(view,config);pa=audit_program(view,built)
 if pa.status!='pass':raise ValueError('projected Program audit failed')
 ex=export(built,ExportConfig());xa=check_export(ex.source,built.program)
 if xa['status']!='pass':raise ValueError('projected export audit failed')
 return plan,view,proof,built,pa,ex,xa,source
