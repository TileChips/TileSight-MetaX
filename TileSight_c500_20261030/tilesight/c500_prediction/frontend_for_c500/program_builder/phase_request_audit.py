"""Independent full official-contract delta check for shared request phases.

Does not call/import the producer or trust its claimed byte/segment plan.
"""
from dataclasses import replace
from ..execution_ir.schema import encode,Diagnostic
from ..unified_workflow.contracts import ProgramAudit,AUDIT_VERSION
from .api import audit_program
RULE='memory.independent_request_phase/1'

def audit_phase_program(ir,result):
    from tilesight import program_to_snapshot
    from tilesight.modeling.program.contract import Sequence,Loop,Load
    base=audit_program(ir,result.original);checks=list(base.checks);errors=list(base.diagnostics);ns={n.id:n for n in ir.nodes};ds={d.id:d for d in ir.domains}
    def ck(key,ok,msg):
        checks.append((key,'pass'if ok else 'failed: '+msg))
        if not ok:errors.append(Diagnostic('PHASE_'+key,'error',msg,(),'blocks analyze'))
    ck('base',base.status=='pass','canonical ungrouped Program must independently pass first')
    try:
        expected={};claimed={p['id']:p for p in result.groups}
        for alignment in ir.alignments:
            if alignment.relation!='independent_request_phase':continue
            ids=alignment.nodes;a,b=(ns[k]for k in ids);ident=alignment.id+'_load';parent=[n for n in ir.nodes if all(x in n.children for x in ids)]
            ck('adjacency',len(parent)==1 and parent[0].kind in {'sequence','parallel'}and parent[0].children.index(ids[1])==parent[0].children.index(ids[0])+1,'no crossed computation/control/sync')
            ck('pure_read',all(n.kind=='read'and n.condition is None and not n.primitive_work for n in (a,b)),'read-only phase')
            ck('domains',a.work.domains==b.work.domains and len(a.work.domains)==1 and ds[a.work.domains[0]].kind=='threads'and ds[a.work.domains[0]].extent.value==256,'participants only once')
            ck('widths',a.work.unit==b.work.unit=='bytes'and a.work.per_invocation.value==b.work.per_invocation.value==16,'two16B perthread segments')
            def ev(e,t):
                if e.op=='const':return e.value
                if e.op=='symbol'and e.symbol=='tx':return t
                vals=[ev(x,t)for x in e.args]
                if e.op=='add':return sum(vals)
                if e.op=='mul':
                    import math
                    return math.prod(vals)
                raise ValueError('unexpected offset expression')
            seen=[]
            for t in range(256):
                for n in (a,b):seen.extend(range(int(ev(n.address.byte_offset,t)),int(ev(n.address.byte_offset,t))+16))
                lo,hi=(ev(n.destination_address.byte_offset,t)for n in (a,b))
                ck('disjoint_'+str(t),lo+16<=hi or hi+16<=lo,'no destination overwrite')
            ck('source_union',len(seen)==len(set(seen))==8192 and set(seen)==set(range(8192)),'complete shared source bytes exactly once')
            ck('masks',all(n.address.mask.op==n.destination_address.mask.op=='const'and n.address.mask.value is True and n.destination_address.mask.value is True for n in (a,b)),'no masked requests dropped')
            ck('same_buffers',a.address.buffer==b.address.buffer and a.destination_address.buffer==b.destination_address.buffer and a.address.space==b.address.space=='shared'and a.destination_address.space==b.destination_address.space=='private','unchanged real buffers')
            md={'rule_id':RULE,'ir_nodes':list(ids),'source_buffer':a.address.buffer,'destination_buffer':a.destination_address.buffer,'segments':[{'ir_node':n.id,'source_address':encode(n.address),'destination_address':encode(n.destination_address),'bytes_per_thread':16}for n in (a,b)],'completion_assumption':'one completion boundary for independent logical request phase; physical issue/overlap not certified','total_logical_bytes':8192}
            expected[ident]=(ids,md)
            ck('plan_'+ident,ident in claimed and claimed[ident]['nodes']==ids and claimed[ident]['metadata']==md and claimed[ident]['bytes']==8192,'producer receipt matches independently derived IR plan')
        ck('group_inventory',set(expected)==set(claimed),'extra or omitted phase')
        oldpaths={s.op.op_id:s.path for s in result.original.program.op_sites()};paths={s.op.op_id:s.path for s in result.built.program.op_sites()}
        replaced={k for ids,md in expected.values()for k in ids}
        expected_map=[m for m in result.original.node_mapping if not set(m.ir_nodes)&replaced];expected_proj=[p for p in result.original.projections if not set(p.ir_nodes)&replaced]
        for ident,(ids,md)in expected.items():
            found=[m for m in result.built.node_mapping if m.ir_nodes==ids];ck('mapping_'+ident,len(found)==1 and found[0].program_paths==(paths.get(ident),)and found[0].rule_id==RULE,'exact many-to-one mapping')
            ps=[p for p in result.built.projections if p.ir_nodes==ids];ck('projection_'+ident,len(ps)==1 and ps[0].rule_id==RULE and ps[0].program_nodes==(paths.get(ident),)and ps[0].count_formula.value==8192 and bool(ps[0].lost_information)and bool(ps[0].evidence),'explicit approximation, address provenance and byte conservation')
        ck('other_mapping',[m for m in result.built.node_mapping if not set(m.ir_nodes)&replaced]==expected_map,'all other mappings unchanged')
        ck('other_projection',[p for p in result.built.projections if not set(p.ir_nodes)&replaced]==expected_proj,'all other projections unchanged')
        def transform(node):
            if isinstance(node,Sequence):
                children=list(node.children)
                for ident,(ids,md)in expected.items():
                    pos=[i for i,v in enumerate(children)if getattr(v,'op_id',None)in ids]
                    if not pos:continue
                    if len(pos)!=2 or pos[1]!=pos[0]+1:raise ValueError('actual official phase not adjacent')
                    first,second=(children[i]for i in pos)
                    if type(first)is not Load or type(second)is not Load or first.source!=second.source or first.destination!=second.destination or first.reads!=second.reads or first.writes!=second.writes:raise ValueError('actual official storage changed')
                    children[pos[0]]=replace(first,op_id=ident,bytes=8192,metadata=md);children.pop(pos[1])
                return replace(node,children=tuple(transform(v)for v in children))
            if isinstance(node,Loop):return replace(node,body=transform(node.body),prologue=transform(node.prologue),epilogue=transform(node.epilogue))
            return node
        expected_program=replace(result.original.program,launches=tuple(replace(l,body=transform(l.body))for l in result.original.program.launches))
        ck('whole_program',program_to_snapshot(expected_program)==program_to_snapshot(result.built.program),'only declared phase grouping may differ; all math, traffic, sync, order, launch and resources retained')
    except Exception as ex:ck('audit_exception',False,type(ex).__name__+': '+str(ex))
    return ProgramAudit(AUDIT_VERSION,'pass'if not errors else 'failed','program-independent-phase/1',tuple(checks),tuple(errors),'explicit logical request phase; hardware issue/overlap remains unverified')
