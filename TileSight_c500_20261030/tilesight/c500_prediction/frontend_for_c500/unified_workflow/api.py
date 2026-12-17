"""M1 current-attempt gates. Unsupported cases cannot consume older success."""
from dataclasses import dataclass
from pathlib import Path
import ast
import hashlib
import importlib.util
from ..compiler_frontend.api import extract,audit_evidence,FrontendConfig
from ..program_builder.api import build,audit_program,export
from ..program_builder.contracts import BuildConfig,ExportConfig
from ..program_builder.lowering import POLICY,RULES

@dataclass(frozen=True)
class StageOutcome:
    stage: str
    status: str
    detail: str

def check_export(source,program):
    """Static dependency denial plus actual reconstruction. No snapshot input."""
    tree=ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[node.module] if isinstance(node,ast.ImportFrom) else [n.name for n in node.names]
            for name in names:
                if name not in {'dataclasses','json','tilesight','tilesight.modeling.ops.schema','tilesight.modeling.program.contract'}:raise ValueError('export dependency outside official TS/stdlib: '+str(name))
        if isinstance(node,ast.Name) and node.id in {'open','eval','exec','__import__','program_from_snapshot','analyze'}:raise ValueError('forbidden export operation '+node.id)
        if isinstance(node,ast.Attribute) and node.attr in {'read_text','read_bytes','analyze','program_from_snapshot'}:raise ValueError('forbidden export operation '+node.attr)
    env={'__name__':'cpu_audited_export'}
    exec(compile(source,'<official export audit>','exec'),env)
    from tilesight import program_to_snapshot
    expected=program_to_snapshot(program)
    if program_to_snapshot(env['build_program']())!=expected or program_to_snapshot(env['build_variant'](**env['ORIGINAL_PARAMETERS']))!=expected:raise ValueError('export construction mismatch')
    try:env['build_variant'](grid=(0,0,0))
    except ValueError:pass
    else:raise ValueError('unverified new parameter domain accepted')
    return {'schema':'ts-c500.m1.export-audit/1','status':'pass','source_sha256':hashlib.sha256(source.encode()).hexdigest(),'fixed_and_original_variant_equal':True,'new_domain_rejected':True,'dependency_check':'static whitelist and actual CPU reconstruction; isolated replay separate'}

def prepare(bundle,frontend_config=None,build_config=None):
    front=extract(bundle,frontend_config or FrontendConfig());ir=front.execution_ir
    evidence_audit=audit_evidence(bundle,ir,front.source_alignment)
    if evidence_audit.status!='pass':return front,evidence_audit,None,None,None,None
    built=build(ir,build_config or BuildConfig(projection_rules=RULES,cost_policy_version=POLICY))
    program_audit=audit_program(ir,built)
    if program_audit.status!='pass':return front,evidence_audit,built,program_audit,None,None
    exported=export(built,ExportConfig())
    export_audit=check_export(exported.source,built.program)
    return front,evidence_audit,built,program_audit,exported,export_audit

def require_fresh_attempt(path):
    p=Path(path)
    if p.exists():raise FileExistsError('attempt exists; no old success reuse: '+str(p))
    p.mkdir(parents=True)
    return p
