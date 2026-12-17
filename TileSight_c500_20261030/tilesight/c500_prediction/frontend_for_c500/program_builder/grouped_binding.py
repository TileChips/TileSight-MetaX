"""Bind source-proved Grouped gates/addresses using official Program types.

No archive reader, tensor input, measurement or latency parameter is accepted.
The exported helper has only official TS/stdlib dependencies.
"""
import ast,inspect,json,hashlib


def _bind_grouped(program, plan, with_cache):
    from dataclasses import replace
    import json
    from tilesight.modeling.program.contract import Load,Store,Compute,Sequence,Loop,FromWorkGroup,WorkAxis,WorkUnits,WorkGroup,WorkRun,ExplicitOrder,Buffer,TileAccess,Projection
    from tilesight.modeling.ops.schema import TensorOperandSpec,TensorResultSpec
    if len(program.launches)!=1:raise ValueError('one grouped launch required')
    launch=program.launches[0];root=launch.body
    if not isinstance(root,Sequence)or dict(launch.metadata).get('grouped_binding'):raise ValueError('unbound flat source launch required')
    children=list(root.children);ids=[getattr(n,'op_id',getattr(n,'loop_id',None))for n in children]
    if ids.count('read_active_gate')!=1 or ids.count('group_search_complete')!=1 or ids.count('search_native_work')!=1:raise ValueError('source gate boundaries missing')
    search=children[ids.index('search_native_work')]
    if not isinstance(search,Compute):raise ValueError('native search owner required')
    split={v['op_class']:v for v in plan['native_gate_split']}
    def native_part(common):
        operations=[];attrs=dict(search.spec.attrs);primitive=json.loads(attrs['primitive_work']);parts=[]
        for op in search.spec.operations:
            data=split[op.op_class]
            if op.count!=data['original_count_per_CTA']:raise ValueError('native original count drift')
            count=data['common_count_per_CTA']if common else data['conditional_count_per_CTA']
            if count:
                operations.append(replace(op,count=count));part=dict(next(v for v in primitive if v['op_class']==op.op_class))
                part['source_instructions']=data['common_sources']if common else data['conditional_sources']
                part['numerator']=len(part['source_instructions']);part['actual_count']={'$type':'Expr','op':'const','dtype':'i64','args':[],'value':part['numerator'],'symbol':None,'buffer':None}
                part['path_policy']='unconditional entry-block sources'if common else'active grouped search sources';parts.append(part)
        attrs['primitive_work']=json.dumps(parts,sort_keys=True);attrs['binding_native_scope']='unconditional gate'if common else'conditional search'
        if common:
            attrs['ir_node']='search_native_work entry-block subset';attrs['destination_address']='logical carrier for source entry-block gate SSA, not a physical occupancy allocation';attrs['value_expression']='source blockIdx.x>>5 and signed comparison with s_cum[16]'
            spec=replace(search.spec,op_id='active_gate_native',operations=tuple(operations),
                operands=(TensorOperandSpec('gate_word',(1,),'i32'),),result=TensorResultSpec('active_gate_token',(1,),'i32'),attrs=attrs)
            return replace(search,op_id='active_gate_native',spec=spec,reads=('gate_word',),writes=('active_gate_token',),metadata={'source_binding':'unconditional source gate SSA; existing native demands moved, not added'})
        return replace(search,spec=replace(search.spec,operations=tuple(operations),attrs=attrs))
    children[ids.index('search_native_work')]=native_part(False)
    first=ids.index('read_active_gate')+1;last=ids.index('group_search_complete')
    if first>=last:raise ValueError('bad search gate range')
    search_body=Sequence(tuple(children[first:last]),name='source_search_body')
    matrix_body=Sequence(tuple(children[last+1:]),name='source_matrix_body')
    false=set(plan['false_ops']);seen=set();addressed=set()
    def visit(n):
        ident=getattr(n,'op_id',None)
        if ident in false:
            seen.add(ident);return Loop('source_false_'+ident,0,n)
        if isinstance(n,(Load,Store))and'global'in(n.source,n.destination)and with_cache:
            if ident not in plan['accesses']or n.access is not None:raise ValueError('unregistered grouped global site')
            s=plan['accesses'][ident]
            if float(n.bytes)!=s['transaction_bytes']:raise ValueError('source lane-issued byte mismatch')
            addressed.add(ident)
            access=TileAccess(tensor=s['tensor'],index_map=Projection(tuple(s['work_axes'])),tile_shape=tuple(s['tile_shape']),
                element_bytes=s['element_bytes'],valid_shape=tuple(s['valid_shape']),tensor_shape=tuple(s['tensor_shape']),
                transaction_bytes=s['transaction_bytes'],allocation_bytes=s['allocation_bytes'],access_id=s['access_id'])
            return replace(n,bytes=None,access=access)
        if isinstance(n,Sequence):return replace(n,children=tuple(visit(c)for c in n.children))
        if isinstance(n,Loop):return replace(n,body=visit(n.body),prologue=visit(n.prologue),epilogue=visit(n.epilogue))
        return n
    body=replace(root,children=tuple(children[:first])+(native_part(True),
        Loop('source_search_gate',FromWorkGroup(),search_body),children[last],
        Loop('source_matrix_gate',FromWorkGroup(),matrix_body)))
    body=visit(body)
    if seen!=false or(with_cache and addressed!=set(plan['accesses'])):raise ValueError('incomplete gate/cache mapping')
    groups=(('active',WorkGroup(loop_trip_counts=(('source_search_gate',1),('source_matrix_gate',1)))),
            ('inactive',WorkGroup(loop_trip_counts=(('source_search_gate',0),('source_matrix_gate',0)))))
    units=WorkUnits(groups,tuple(WorkRun(name,count)for name,count in [('active',1024),('inactive',512)]))
    metadata=dict(launch.metadata)
    metadata.update(grouped_binding='c500.grouped.bound-input/1',source_physical_grid=(1536,1,1),logical_grid_scope='expert/m/n coordinates; inactive m2 expert coordinate is a label never consumed by guarded accesses',
                    binding_plan_sha256=plan['plan_sha256'],predicate_carrier_scope='logical source SSA token, not measured physical register occupancy')
    if with_cache:metadata['cache_channel']='c500.grouped.tile-cache/1'
    token=Buffer('active_gate_token','register',(1,),'i32')
    bound=replace(launch,body=body,work_axes=tuple(WorkAxis(name,extent)for name,extent in plan['logical_axes']),grid=(1536,1,1),
        work_units=units,dispatch_order=ExplicitOrder(tuple(tuple(c)for c in plan['logical_order']),'source_grouped_bx_order'),
        buffers=launch.buffers+(token,),metadata=metadata)
    return replace(program,launches=(bound,))


def export_bound_program(original_source,plan,with_cache):
    if plan['schema']!='c500.grouped.bound-input/1'or type(with_cache)is not bool:raise ValueError('explicit grouped plan/cache flag required')
    payload={k:plan[k]for k in ('logical_axes','logical_order','false_ops','native_gate_split')}
    payload['accesses']={k:{f:v for f,v in s.items()if f not in('source_address','physical_region','issued_byte_scope')}for k,s in plan['accesses'].items()}
    payload['plan_sha256']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    tree=ast.parse(original_source);builds=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='_build']
    if len(builds)!=1:raise ValueError('one explicit builder required')
    returns=[n for n in ast.walk(builds[0])if isinstance(n,ast.Return)]
    if len(returns)!=1 or not isinstance(returns[0].value,ast.Call)or not isinstance(returns[0].value.func,ast.Name)or returns[0].value.func.id!='_finish':raise ValueError('unexpected explicit builder finish')
    ret=returns[0];ret.value=ast.Call(ast.Name('_bind_grouped',ast.Load()),[ret.value,ast.parse(repr(payload),mode='eval').body,ast.Constant(with_cache)],[])
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)+'\n\n'+inspect.getsource(_bind_grouped)+'\n'
