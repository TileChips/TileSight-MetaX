"""Deterministic unordered provenance; source-grounded resource identities.

No execution node, child sequence, dependency, work amount, shape or dtype is
canonicalized away. Duplicate/conflicting resources are rejected, not merged.
"""
import ast
from dataclasses import fields,is_dataclass,replace
from .parsers.static import call,name
from ..execution_ir.schema import SourceRef,Alignment,Diagnostic
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

REVISION='ts-c500.resource-identity-provenance/2'

def canonical_metadata(ir):
    memo={}
    def walk(x,field_name=None):
        if isinstance(x,SourceRef):return x
        if isinstance(x,tuple):
            if x and all(isinstance(v,SourceRef) for v in x):
                return tuple(sorted(set(x) if field_name=='sources' else x,key=lambda r:(r.artifact_id,r.sha256,r.layer,r.locator,r.compile_instance,r.origin)))
            return tuple(walk(v) for v in x)
        if not is_dataclass(x):return x
        if id(x) in memo:return memo[id(x)]
        updates={}
        for f in fields(x):
            old=getattr(x,f.name);new=tuple(sorted(old)) if isinstance(x,Alignment) and f.name=='nodes' else walk(old,f.name)
            if new!=old:updates[f.name]=new
        result=replace(x,**updates) if updates else x;memo[id(x)]=result;return result
    return walk(ir)

def resource_errors(bundle,ir):
    """Read source allocation statements by identity+line, across launch regions.

    TIR and MACA shapes are separate facts, not interchangeable estimates of
    physical register allocation. Existing family auditors additionally check
    the actual Buffer lowering/dtype and full native graph.
    """
    by={a.id:a for a in bundle.artifacts};errors=[]
    tir=ast.parse(by['tir'].payload);allocs=[]
    for st in ast.walk(tir):
        if isinstance(st,ast.Assign) and len(st.targets)==1 and isinstance(st.targets[0],ast.Name) and isinstance(st.value,ast.Call) and name(st.value.func) in ('T.sblock_alloc_buffer','T.alloc_buffer'):
            try:shape=tuple(ast.literal_eval(st.value.args[0]))
            except (ValueError,TypeError):continue
            allocs.append((st.targets[0].id,st.lineno,shape))
    import re
    arrays=[(m[2],by['compile_input'].payload[:m.start()].count('\n')+1,(int(m[3]),),m[1]) for m in re.finditer(r'(half_t|bfloat16_t|float|int64_t|int) (\w+)\[(\d+)\];',by['compile_input'].payload)]
    for r in ir.resources:
        prefix='TIR_logical_shape_' if r.name.startswith('TIR_logical_shape_') else 'MACA_private_shape_' if r.name.startswith('MACA_private_shape_') else None
        if not prefix:continue
        ident=r.name[len(prefix):];source='tir' if prefix.startswith('TIR') else 'compile_input';entries=allocs if source=='tir' else arrays
        refs=[s for s in r.fact.sources if s.artifact_id==by[source].id and s.sha256==by[source].receipt.sha256 and s.layer==source]
        try:shape=ast.literal_eval(r.fact.value)
        except (ValueError,TypeError,SyntaxError):errors.append(r.name+':shape fact is not a literal source tuple');continue
        matches=[a for a in entries if a[0]==ident and a[2]==shape and any(s.locator==str(a[1]) for s in refs)]
        if len(matches)!=1:errors.append(r.name+':identity/shape/declaration source conflict')
        if r.fact.origin!='static_parse' or r.model_consumed:errors.append(r.name+':logical source resource must not claim measured physical allocation')
    return errors

def audit_resources(bundle,ir):
    try:errors=resource_errors(bundle,ir)
    except (ValueError,KeyError,TypeError) as exc:errors=[str(exc)]
    by={a.id:a for a in bundle.artifacts};sources=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent source allocation identity','compile_00/jit_00') for k in ('tir','compile_input'))
    line=AuditLine('resource_identity_and_scope',sources,ir.stages[0].symbol,'source allocations, not occupancy','distinct TIR CTA logical and compiled per-thread private shape identities',ir.stages[0].roots,None,REVISION,'conflict' if errors else 'mapped','; '.join(errors))
    diagnostics=tuple(Diagnostic('RESOURCE_SOURCE_IDENTITY','error',e,(),'resource semantics not accepted') for e in errors)
    return EvidenceAudit('ts-c500.evidence-audit/2','partial' if errors else 'pass',REVISION,'independent statement/shape/declaration source matching',(line,),diagnostics,'not a physical register allocation or cost estimate')
