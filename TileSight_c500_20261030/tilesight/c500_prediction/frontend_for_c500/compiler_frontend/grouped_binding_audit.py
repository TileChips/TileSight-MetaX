"""Independent archived-parameter/source and official Program gate audits."""
import bisect,hashlib,json,math
from dataclasses import replace
from .grouped_contract import model
from .grouped_audit import physical_maps
from ..execution_ir.schema import encode


def pin(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def audit_sources(bundle,ir,plan,case_definition,case_sha256):
    data,f=model(bundle);by,*_=data
    if plan['schema']!='c500.grouped.bound-input/1'or plan['source_ir_sha256']!=pin(encode(ir))or plan['compiled_source_sha256']!=by['compile_input'].receipt.sha256 or plan['case_definition_sha256']!=case_sha256:raise ValueError('source/input identity mismatch')
    params=case_definition['semantic_parameters']
    if plan['input_parameters']!=params or params['batch_sizes_values']!=[256]*16 or params['batch_offsets_values']!=list(range(0,4096,256))or params['batch_padded_offsets_values']!=params['batch_offsets_values']:raise ValueError('unsupported actual input domain')
    # Existing independent physical verifier reparses actual MACA, not the
    # extractor: complete A/B/C local bijections, B prefetch parity/distance,
    # final A127 and K16 fragment repeated issues.
    a,b,c=physical_maps(data)
    if(len(a),len(b),len(c))!=(4096,4096,16384):raise ValueError('source tile bijection')
    source=by['compile_input'].payload
    required=['(batch_sizes[g] + 127) >> 7','blockIdx.x) >> 5) < ((int*)s_cum)[16]','__1 < 4','lo[0] = (mid + 1)','hi[0] = mid','actual_rows = min(128, (condval_1 - row[0]))']
    if not all(t in source for t in required):raise ValueError('unproved source gate/search/rows')
    prefix=[sum(math.ceil(n/128)for n in params['batch_sizes_values'][:i])for i in range(17)]
    expected=[]
    for bx in range(1536):
        mtile,n=divmod(bx,32);active=mtile<prefix[-1]
        if active:
            expert=bisect.bisect_right(prefix,mtile)-1;m=mtile-prefix[expert];start=params['batch_offsets_values'][expert]+m*128
            if not(0<=expert<16 and 0<=m<2 and start>=0 and start+128<=4096):raise ValueError('source active tile bounds')
            coord=[expert,m,n]
        else:expert=None;start=None;coord=[(bx-1024)//32,2,n]
        expected.append({'bx':bx,'active':active,'logical_coordinate':coord,'expert':expert,'m_start':start})
    if plan['routes']!=expected or plan['logical_order']!=[r['logical_coordinate']for r in expected]or plan['logical_axes']!=[['expert',16],['m',3],['n',32]]or plan['active_CTAs']!=1024 or plan['inactive_CTAs']!=512 or plan['physical_grid']!=[1536,1,1]or plan['threads']!=128:raise ValueError('CTA routing/gate changed')
    if plan['matrix_FLOPs']!=2*sum(params['batch_sizes_values'])*4096*4096:raise ValueError('matrix work not original math')
    nodes={n.id:n for n in ir.nodes};ins={i.source.locator:i for i in ir.native_functions[0].instructions};native=nodes['search_native_work'];split=plan['native_gate_split']
    if len(split)!=len(native.primitive_work):raise ValueError('native source ownership missing')
    unconditional=[]
    for old,part in zip(native.primitive_work,split):
        common=[r for r in old.source_instructions if ins[r.locator].block==ir.native_functions[0].blocks[0]]
        conditional=[r for r in old.source_instructions if r not in common]
        if part['op_class']!=old.op_class or part['original_count_per_CTA']!=old.numerator*128 or part['common_sources']!=encode(tuple(common))or part['conditional_sources']!=encode(tuple(conditional))or part['common_count_per_CTA']!=len(common)*128 or part['conditional_count_per_CTA']!=len(conditional)*128:raise ValueError('native gate count/source split mismatch')
        unconditional.extend(ins[r.locator]for r in common)
    if sorted(i.opcode for i in unconditional)!=['icmp','lshr']:raise ValueError('unconditional source gate owners changed')
    false=['invalid_offset_zero','invalid_size_zero','prefetch_B0_zero','prefetch_B0_zero_store','prefetch_B_next_zero','prefetch_B_next_zero_store','load_A_0_zero','load_A_0_zero_store','load_A_1_zero','load_A_1_zero_store']
    if plan['false_ops']!=false:raise ValueError('false source branches not closed')
    bs={x.id:x for x in ir.buffers}
    for view,public in [('A','public_a'),('B','public_b')]:
        if bs[view].alias_of!=public or bs[view].byte_offset.value!=0 or bs[view].shape!=bs[public].shape:raise ValueError('canonical storage identity lost')
    layout={'read_prefix_size':('batch_sizes',['prefix_loop'],[1],4,512,4),'load_group_offset':('batch_offsets',['expert'],[1],4,512,4),
        'load_group_size':('batch_sizes',['expert'],[1],4,512,4),'prefetch_B0':('public_b',['expert','n'],[1,32,128],2,8192,8192),
        'prefetch_B_next':('public_b',['expert','n','pipeline_main_loop'],[1,32,128],2,8192,8192),
        'load_A_0':('public_a',['expert','m','pipeline_main_loop'],[128,32],2,8192,8192),'load_A_1':('public_a',['expert','m'],[128,32],2,8192,8192),
        'store_output':('C',['expert','m','n'],[128,128],2,32768,32768)}
    if set(plan['accesses'])!=set(layout):raise ValueError('global source site coverage')
    for ident,(tensor,key,tile,width,issued,allocation)in layout.items():
        s=plan['accesses'][ident];node=nodes[ident];addr=node.destination_address if ident=='store_output'else node.address
        if(s['tensor'],s['work_axes'],s['tile_shape'],s['valid_shape'],s['element_bytes'],s['transaction_bytes'],s['allocation_bytes'])!=(tensor,key,tile,tile,width,issued,allocation)or s['tensor_shape']!=[v.value for v in bs[tensor].shape]or s['source_address']!=encode(addr)or s['access_id']!=ident:raise ValueError('grouped cache mapping/byte type changed')
    return {'status':'pass','active_CTAs':1024,'helper_only_CTAs':512,'matrix_FLOPs':plan['matrix_FLOPs'],'source_physical_maps':'independent MACA staging/fragment/prefetch/tail/output proof passed',
        'gate_native_sources':encode(tuple(i.source for i in unconditional)),'false_padding_branches_proved':false,
        'actual_input_parameters_sha256':case_sha256,'original_IR_unchanged':True,'metadata_issued_traffic':'128 duplicate lane reads retained as512 issued bytes;4 unique/resident bytes, not physical transaction certification'}


def audit_program(original,candidate,plan,with_cache):
    from tilesight import program_to_snapshot
    from tilesight.modeling.program.contract import Compute,Load,Store,Loop,Sequence,FromWorkGroup
    oldsites={s.op.op_id:s for s in original.op_sites()};sites={s.op.op_id:s for s in candidate.op_sites()}
    if set(sites)!=set(oldsites)|{'active_gate_native'}:raise ValueError('extra/missing Program operations')
    launch=candidate.launches[0];oldlaunch=original.launches[0];units=launch.effective_work_units()
    oldmeta=dict(oldlaunch.metadata);meta=dict(launch.metadata)
    if any(meta.get(k)!=v for k,v in oldmeta.items())or meta.get('grouped_binding')!='c500.grouped.bound-input/1'or meta.get('binding_plan_sha256')!=pin(plan)or meta.get('cache_channel')!=('c500.grouped.tile-cache/1'if with_cache else None):raise ValueError('launch source/binding metadata drift')
    for field in ('threads','cluster','residency','scheduler','requires_arch','storage_groups'):
        if getattr(launch,field)!=getattr(oldlaunch,field):raise ValueError('unregistered physical/resource policy change')
    from tilesight.modeling.program.contract import walk_loops
    oldloops={n.loop_id for _,n in walk_loops(oldlaunch.body)};newloops={n.loop_id for _,n in walk_loops(launch.body)}
    if newloops-oldloops!={'source_search_gate','source_matrix_gate',*('source_false_'+k for k in plan['false_ops'])}:raise ValueError('unregistered conditional loop')
    if launch.physical_grid!=(1536,1,1)or[(a.name,a.extent)for a in launch.work_axes]!=[('expert',16),('m',3),('n',32)]or list(launch.instance_coordinates())!=[tuple(c)for c in plan['logical_order']]:raise ValueError('Program launch/mapper changed')
    if [(r.group_id,r.count)for r in units.order]!=[('active',1024),('inactive',512)]:raise ValueError('wrong gate instance counts')
    groups=dict(units.groups)
    for gid,count in [('active',1),('inactive',0)]:
        if dict(groups[gid].loop_trip_counts)!={'source_search_gate':count,'source_matrix_gate':count}or groups[gid].effective_fractions:raise ValueError('gate is not true zero/one trip binding')
    root=oldlaunch.body;ids=[getattr(n,'op_id',getattr(n,'loop_id',None))for n in root.children];start=ids.index('read_active_gate')+1;end=ids.index('group_search_complete')
    def opids(n):
        if hasattr(n,'op_id'):return {n.op_id}
        if isinstance(n,Sequence):return set().union(*(opids(c)for c in n.children))
        if isinstance(n,Loop):return opids(n.body)
        return set()
    search_ids=set().union(*(opids(n)for n in root.children[start:end]));matrix_ids=set().union(*(opids(n)for n in root.children[end+1:]))
    common_ids=set(oldsites)-search_ids-matrix_ids
    for ident,site in sites.items():
        chain=site.loop_ids
        if ident in common_ids or ident=='active_gate_native':
            if 'source_search_gate'in chain or'source_matrix_gate'in chain:raise ValueError('unconditional helper improperly gated')
        elif ident in search_ids:
            if'source_search_gate'not in chain or'source_matrix_gate'in chain:raise ValueError('search gate placement')
        elif ident in matrix_ids:
            if'source_matrix_gate'not in chain or'source_search_gate'in chain:raise ValueError('matrix gate placement')
        if ident in plan['false_ops']and'source_false_'+ident not in chain:raise ValueError('padding false path priced')
    # Verify demand ownership directly: each original scalar class is split
    # into disjoint source subsets with the exact original per-active sum.
    oldsearch=oldsites['search_native_work'].op;newsearch=sites['search_native_work'].op;gate=sites['active_gate_native'].op
    common={o.op_class:o for o in gate.spec.operations};conditional={o.op_class:o for o in newsearch.spec.operations}
    oldops={o.op_class:o for o in oldsearch.spec.operations}
    if set(common)!={p['op_class']for p in plan['native_gate_split']if p['common_count_per_CTA']}or set(conditional)!={p['op_class']for p in plan['native_gate_split']if p['conditional_count_per_CTA']}:raise ValueError('extra/missing native work class')
    for part in plan['native_gate_split']:
        a=common.get(part['op_class']);b=conditional.get(part['op_class'])
        if(a.count if a else 0)!=part['common_count_per_CTA']or(b.count if b else 0)!=part['conditional_count_per_CTA']:raise ValueError('native helper omission/double charge')
        for op in (a,b):
            if op is not None and replace(op,count=oldops[part['op_class']].count)!=oldops[part['op_class']]:raise ValueError('native scalar physical cost changed')
    if replace(newsearch.spec,operations=oldsearch.spec.operations,attrs=oldsearch.spec.attrs)!=oldsearch.spec:raise ValueError('search spec precision/shape changed')
    for field in ('engine','actor','timing','latency_extra_s','effective_fraction'):
        if getattr(gate,field)!=getattr(oldsearch,field):raise ValueError('new gate numeric timing/engine override')
    if gate.reads!=('gate_word',)or gate.writes!=('active_gate_token',):raise ValueError('gate source SSA operands wrong')
    for op,field in [(gate,'common_sources'),(newsearch,'conditional_sources')]:
        p=json.loads(dict(op.spec.attrs)['primitive_work']);refs={v['op_class']:v['source_instructions']for v in p}
        expected={v['op_class']:v[field]for v in plan['native_gate_split']if v[field]}
        if refs!=expected:raise ValueError('source instruction ownership metadata drift')
    if len(launch.buffers)!=len(oldlaunch.buffers)+1 or launch.buffers[:-1]!=oldlaunch.buffers or launch.buffers[-1].name!='active_gate_token':raise ValueError('unregistered resource/SSA change')
    for ident,s in sites.items():
        if ident not in plan['accesses']:continue
        a=getattr(s.op,'access',None);p=plan['accesses'][ident]
        if with_cache:
            if a is None or(a.tensor,list(a.index_map.work_axes),list(a.tile_shape),a.element_bytes,a.executed_bytes,a.effective_allocation_bytes,list(a.tensor_shape))!=(p['tensor'],p['work_axes'],p['tile_shape'],p['element_bytes'],p['transaction_bytes'],p['allocation_bytes'],p['tensor_shape']):raise ValueError('cache fields mismatch')
        elif a is not None or s.op.bytes!=oldsites[ident].op.bytes:raise ValueError('gate-only control contains cache changes')
    # Independent normalisation restores only the explicitly audited changes.
    def restore(n):
        if n is None:return [None]
        ident=getattr(n,'op_id',None)
        if ident=='active_gate_native':return []
        if isinstance(n,Loop)and(n.loop_id in('source_search_gate','source_matrix_gate')or n.loop_id.startswith('source_false_')):
            if n.loop_id.startswith('source_false_')and n.trip_count!=0:raise ValueError('false loop not zero')
            if n.loop_id in('source_search_gate','source_matrix_gate')and not isinstance(n.trip_count,FromWorkGroup):raise ValueError('gate is fixed rather than group bound')
            return restore(n.body.children[0])if isinstance(n.body,Sequence)and len(n.body.children)==1 else [v for c in n.body.children for v in restore(c)]if isinstance(n.body,Sequence)else restore(n.body)
        if isinstance(n,Sequence):return [replace(n,children=tuple(v for c in n.children for v in restore(c)))]
        if isinstance(n,Loop):return [replace(n,body=restore(n.body)[0],prologue=restore(n.prologue)[0],epilogue=restore(n.epilogue)[0])]
        if ident=='search_native_work':n=replace(n,spec=oldsearch.spec)
        if isinstance(n,(Load,Store))and ident in plan['accesses']:n=replace(n,access=None,bytes=oldsites[ident].op.bytes)
        return [n]
    restored=replace(candidate,launches=(replace(oldlaunch,body=restore(launch.body)[0]),))
    if program_to_snapshot(restored)!=program_to_snapshot(original):raise ValueError('unexplained Program semantics difference')
    return {'status':'pass','source_gate_and_false_paths':'pass','whole_Program_unchanged_after_audited_normalisation':True,'native_demands_preserved_per_active_CTA':True,'physical_grid_CTAs':1536,'matrix_active_CTAs':1024,'cache_enabled':with_cache,'new_numeric_cost_parameters':False}
