"""Optional source-proved normalization value-cost projection. No analyze."""
from dataclasses import replace
from ..compiler_frontend.api import audit_evidence
from ..compiler_frontend.normalization_costs import facts
from ..compiler_frontend.normalization_cost_audit import audit
from ..program_builder.normalization_costs import project
from ..program_builder.api import build,audit_program,export
from ..program_builder.contracts import BuildConfig,ExportConfig
from ..program_builder.lowering import RULES_GROUP
from .api import check_export

def build_audit_export(bundle,ir,config):
 source_audit=audit_evidence(bundle,ir,ir.alignments)
 if source_audit.status!='pass':raise ValueError('original source-to-IR audit failed')
 plan=facts(bundle,ir);view=project(ir,plan);proof=audit(bundle,ir,view,plan)
 if proof['status']!='pass':raise ValueError('normalization source audit failed: '+str(proof))
 if plan['plans']:config=BuildConfig(projection_rules=RULES_GROUP,cost_policy_version='c500.m2.fixed/2')
 built=build(view,config);pa=audit_program(view,built)
 if pa.status!='pass':raise ValueError('normalization Program audit failed: '+str(pa))
 ex=export(built,ExportConfig());xa=check_export(ex.source,built.program)
 if xa['status']!='pass':raise ValueError('normalization export audit failed')
 return plan,view,proof,config,built,pa,ex,xa,source_audit
