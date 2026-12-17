"""Explicit independent shared-read phase projection; IR and configuration only.

One phase accounts aggregate service and a single completion boundary. This
is a declared logical request aggregation, not a hardware co-issue proof.
"""
import ast,json
from dataclasses import dataclass,replace
from .api import build
from .contracts import ProgramNodeMapping,Projection
from ..execution_ir.schema import encode,Expr
RULE='memory.independent_request_phase/1'
@dataclass(frozen=True)
class PhaseBuild:
    original:object
    built:object
    groups:tuple

def _value(e,tx):
    if e.op=='const':return e.value
    if e.op=='symbol' and e.symbol=='tx':return tx
    if e.op=='add':return sum(_value(a,tx)for a in e.args)
    if e.op=='mul':
        r=1
        for a in e.args:r*=_value(a,tx)
        return r
    raise ValueError('phase requires closed affine tx byte offsets')

def _plans(ir):
    ns={n.id:n for n in ir.nodes};bs={b.id:b for b in ir.buffers};ds={d.id:d for d in ir.domains};plans=[]
    for a in ir.alignments:
        if a.relation!='independent_request_phase':continue
        ids=a.nodes
        if len(ids)!=2 or len(set(ids))!=2:raise ValueError('closed two-segment phase required')
        pair=[ns[k]for k in ids];one,two=pair
        parent=[p for p in ir.nodes if all(k in p.children for k in ids)]
        if len(parent)!=1 or parent[0].kind not in {'sequence','parallel'}or list(parent[0].children).index(ids[1])!=list(parent[0].children).index(ids[0])+1:raise ValueError('phase segments must be adjacent in same straight-line sequence')
        if any(n.kind!='read'or n.condition or n.primitive_work or not n.work or n.work.unit!='bytes' for n in pair):raise ValueError('phase only pure explicit reads')
        if one.work.domains!=two.work.domains or len(one.work.domains)!=1:raise ValueError('same participating domain required')
        d=ds[one.work.domains[0]]
        if d.kind!='threads' or d.iterator!='tx' or d.extent.op!='const' or d.extent.value!=256:raise ValueError('closed256 participant domain required')
        if any(n.address.buffer!=one.address.buffer or n.destination_address.buffer!=one.destination_address.buffer or bs[n.address.buffer].space!='shared'or bs[n.destination_address.buffer].space!='private'for n in pair):raise ValueError('shared to one private buffer phase required')
        if any(n.address.mask.op!='const' or n.address.mask.value is not True or n.destination_address.mask.op!='const'or n.destination_address.mask.value is not True for n in pair):raise ValueError('unmasked phase required')
        widths=[n.work.per_invocation.value for n in pair]
        if widths!=[16,16]:raise ValueError('closed two16B logical segments required')
        # Validate all participating offsets, not only one sample thread.
        src=set()
        for tx in range(256):
            destinations=[]
            for n,w in zip(pair,widths):
                lo=_value(n.address.byte_offset,tx);to=_value(n.destination_address.byte_offset,tx)
                interval=set(range(int(to),int(to+w)))
                if any(interval&x for x in destinations):raise ValueError('private destinations overlap')
                destinations.append(interval)
                seg=set(range(int(lo),int(lo+w)))
                if seg&src:raise ValueError('source request phase repeats bytes')
                src|=seg
        if src!=set(range(8192)):raise ValueError('phase must cover proven complete shared input once')
        metadata={'rule_id':RULE,'ir_nodes':list(ids),'source_buffer':one.address.buffer,'destination_buffer':one.destination_address.buffer,'segments':[{'ir_node':n.id,'source_address':encode(n.address),'destination_address':encode(n.destination_address),'bytes_per_thread':w}for n,w in zip(pair,widths)],'completion_assumption':'one completion boundary for independent logical request phase; physical issue/overlap not certified','total_logical_bytes':8192}
        plans.append({'id':a.id+'_load','nodes':ids,'metadata':metadata,'bytes':8192})
    return plans

def build_phase_program(ir,config):
    original=build(ir,config);plans=_plans(ir)
    if not plans:return PhaseBuild(original,original,())
    tree=ast.parse(original.export_source)
    for plan in plans:
        found=[]
        for block in ast.walk(tree):
            body=getattr(block,'body',None)
            if not isinstance(body,list):continue
            for index,stmt in enumerate(body):
                call=stmt.value if isinstance(stmt,ast.Expr)else None
                if isinstance(call,ast.Call)and isinstance(call.func,ast.Name)and call.func.id=='_move'and len(call.args)==9 and isinstance(call.args[2],ast.Constant)and call.args[2].value in plan['nodes']:found.append((body,index,call))
        if len(found)!=2 or found[0][0]is not found[1][0]or found[1][1]!=found[0][1]+1:raise ValueError('export phase adjacency proof failed')
        body,i,call=found[0];other=found[1][2]
        if any(ast.dump(call.args[k])!=ast.dump(other.args[k])for k in (3,4,5,6)):raise ValueError('export phase storage mismatch')
        call.args[2]=ast.Constant(plan['id']);call.args[7]=ast.Constant(plan['bytes']);call.args[8]=ast.parse(repr(plan['metadata']),mode='eval').body;body.pop(found[1][1])
    source=ast.unparse(ast.fix_missing_locations(tree))+'\n';env={};exec(compile(source,'<official-builder-phase-export>','exec'),env);program=env['build_program']()
    paths={s.op.op_id:s.path for s in program.op_sites()};mapping=[];projections=[];members={n:p for p in plans for n in p['nodes']}
    for m in original.node_mapping:
        if not set(m.ir_nodes)&set(members):mapping.append(m)
    for p in original.projections:
        if not set(p.ir_nodes)&set(members):projections.append(p)
    ns={n.id:n for n in ir.nodes}
    for p in plans:
        path=paths[p['id']];mapping.append(ProgramNodeMapping(p['nodes'],(path,),'many_read_requests_to_one_phase',RULE))
        projections.append(Projection(RULE,'1',p['nodes'],(path,),('adjacent pure shared reads','same256 participants','disjoint private destinations','complete8192B source union'),p['metadata']['completion_assumption'],('individual request completion boundaries aggregated; original exact addresses retained in segments',),Expr('const','i64',value=8192),'logical_bytes',tuple(r for k in p['nodes']for r in ns[k].sources),p['nodes']))
    return PhaseBuild(original,replace(original,program=program,node_mapping=tuple(mapping),projections=tuple(projections),export_source=source),tuple(plans))
