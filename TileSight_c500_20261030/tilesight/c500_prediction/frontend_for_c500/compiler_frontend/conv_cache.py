"""Conservative original-envelope cache identities, proven from compiled IR.

This is deliberately a per-source-site abstraction. It does not identify
partially overlapping packets or infer actual masked activity from latency.
"""
import json,hashlib
from tilesight import program_to_snapshot
from ..execution_ir.schema import encode
RULE='c500.conv.source-packet-cache/1'

def symbols(value):
    if isinstance(value,dict):
        if value.get('op')=='load':raise ValueError('data-dependent address/predicate requires a separate binding proof')
        out={value['symbol']} if value.get('op')=='symbol' else set()
        for v in value.values():out.update(symbols(v))
        return out
    if isinstance(value,(list,tuple)):
        out=set()
        for v in value:out.update(symbols(v))
        return out
    return set()

def _ancestors(data):
    nodes={n['id']:n for n in data['nodes']};parents={}
    for n in nodes.values():
        for c in n['children']:parents.setdefault(c,[]).append(n['id'])
    def conditions(key,seen=()):
        if key in seen:raise ValueError('IR ancestor cycle')
        out=[]
        for p in parents.get(key,[]):
            n=nodes[p]
            if n.get('condition') is not None:out.append(n['condition'])
            out.extend(conditions(p,seen+(key,)))
        return out
    return nodes,conditions

def make_plan(ir,program):
    data=encode(ir);nodes,conditions=_ancestors(data);launch=program.launches[0]
    if len(program.launches)!=1 or 'conv'not in ir.case_id:raise ValueError('one qualified Conv core required')
    axes=tuple(a.name for a in launch.work_axes);specs={};global_buffers={b['id']:b for b in data['buffers'] if b['space']=='global'}
    from tilesight.modeling.program.contract import Load,Store,Sequence,Loop,move_executed_bytes
    def visit(node,loops=()):
        if isinstance(node,Sequence):
            for c in node.children:visit(c,loops)
        elif isinstance(node,Loop):
            for part in(node.prologue,node.body,node.epilogue):visit(part,loops+(node.loop_id,))
        elif isinstance(node,(Load,Store))and 'global'in(node.source,node.destination) and move_executed_bytes(node)>0:
            md=dict(node.metadata);key=md.get('ir_node',node.op_id);n=nodes[key]
            if n['kind']not in('read','write'):raise ValueError('global move must own one source IR transfer')
            field='source_address'if node.source=='global'else'destination_address';address=json.loads(md[field]);expected=n['address']if node.source=='global'else n['destination_address']
            if address!=expected or address['space']!='global' or address['buffer']not in global_buffers:raise ValueError('exact global source address/root mismatch')
            deps=symbols(address)|symbols(conditions(key));projection=tuple(a for a in axes if a in deps)+loops
            amount=float(move_executed_bytes(node))
            if node.access is not None or amount%2:raise ValueError('unbound even-byte source packet required')
            specs[node.op_id]={'tensor':address['buffer']+'__'+node.op_id,'work_axes':list(projection),'tile_shape':[int(amount/2)],'element_bytes':2.,'transaction_bytes':amount,'allocation_bytes':amount,'access_id':node.op_id,'source_buffer':address['buffer'],'source_ir_node':key,'address_sha256':hashlib.sha256(json.dumps(address,sort_keys=True).encode()).hexdigest(),'condition_count':len(conditions(key)),'all_launch_dependencies':sorted(set(axes)&deps),'serial_loop_ids':list(loops),'activity_scope':'original declared candidate envelope, not actual masked transactions','alias_scope':'same-source-site atoms; no cross-site or partial-overlap reuse inferred'}
    visit(launch.body)
    if not specs:raise ValueError('no positive global source packets')
    return {'schema':RULE,'case':ir.case_id,'source_IR_sha256':hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest(),'accesses':specs,'original_only':True,'numeric_parameter_changes':False,'limitations':['same key certifies identical source address/predicate packet given retained loop coordinates; different keys may physically overlap','original full envelope issued/allocation bytes retained, no exact activity or physical hit-rate claim','raw physical launch coordinate dependencies retained; no unproved logical swizzle-axis projection']}

def audit(ir,original,candidate,plan):
    """Independent key coverage and complete Program reverse comparison."""
    from tilesight.modeling.program.contract import Load,Store,Sequence,Loop
    from dataclasses import replace
    data=encode(ir);nodes,conditions=_ancestors(data);seen=set();axes=tuple(a.name for a in original.launches[0].work_axes)
    def reverse(n,loops=()):
        if isinstance(n,Sequence):return replace(n,children=tuple(reverse(c,loops)for c in n.children))
        if isinstance(n,Loop):return replace(n,prologue=reverse(n.prologue,loops+(n.loop_id,)),body=reverse(n.body,loops+(n.loop_id,)),epilogue=reverse(n.epilogue,loops+(n.loop_id,)))
        if isinstance(n,(Load,Store))and n.op_id in plan['accesses']:
            spec=plan['accesses'][n.op_id];a=n.access;md=dict(n.metadata);key=md.get('ir_node',n.op_id);source=nodes[key];addr=source['address']if n.source=='global'else source['destination_address'];needed=symbols(addr)|symbols(conditions(key));expected=tuple(x for x in axes if x in needed)+loops
            if a is None or a.index_map.work_axes!=expected or a.tensor!=addr['buffer']+'__'+n.op_id or a.payload_bytes!=a.executed_bytes or a.executed_bytes!=spec['transaction_bytes']or a.effective_allocation_bytes!=a.executed_bytes:raise ValueError('cache atom identity/dependency/byte conservation failure')
            seen.add(n.op_id);return replace(n,access=None,bytes=a.executed_bytes)
        return n
    l=candidate.launches[0];md=dict(l.metadata)
    if md.pop('cache_channel',None)!=RULE:raise ValueError('wrong explicit cache channel')
    if md.pop('conv_cache_scope',None)!='source_site_atoms_original_activity_envelope':raise ValueError('missing conservative envelope declaration')
    restored=replace(candidate,launches=(replace(l,body=reverse(l.body),metadata=md),))
    if seen!=set(plan['accesses']) or program_to_snapshot(restored)!=program_to_snapshot(original):raise ValueError('whole Program changed outside explicit cache fields')
    return {'status':'pass','mapped_global_sites':len(seen),'source_address_and_ancestor_predicate_launch_dependencies_retained':True,'all_enclosing_loop_coordinates_retained':True,'whole_Program_math_loop_sync_bytes_resources_unchanged':True,'scope':'conservative per-source-site candidate-envelope cache, not exact physical address equivalence classes across sites'}
