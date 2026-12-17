"""v2 runtime opt-in: no frontend, IR, raw-source or timing dependency."""
from dataclasses import replace
from tilesight.modeling.program.contract import Load,Store,TileAccess
RULE='c500.gemm.tile-cache/2'


def cache_configuration(program,arch,options,context):
    if len(program.launches)!=1 or dict(program.launches[0].metadata).get('cache_channel')!=RULE:raise ValueError('unregistered cache channel')
    sites=[s for s in program.op_sites()if isinstance(s.op,(Load,Store))and'global'in(s.op.source,s.op.destination)]
    ids={s.op.op_id for s in sites}
    if ids=={'load_matrix_a','load_matrix_b','store_matrix'}:
        expected={'load_matrix_a':('a',('by','k_loop')),'load_matrix_b':('b',('bx','k_loop')),'store_matrix':('c',('by','bx'))}
    elif ids=={'load_matrix_a_initial','load_matrix_b_initial','load_matrix_a_next','load_matrix_b_next','store_matrix'}:
        expected={f'load_matrix_{t}_{p}':(t,('bz',axis)+(('k_loop',)if p=='next'else()))for t,axis in [('a','by'),('b','bx')]for p in ('initial','next')}
        expected['store_matrix']=('c',('bz','by','bx'))
    elif ids=={'load_activation','load_packed_weight','load_weight_scale','load_weight_zero','store_output'}:
        expected={i:(t,axes)for i,t,axes in [('load_activation','activation',('by','K128_loop')),('load_packed_weight','packed_weight',('bx','K128_loop')),('load_weight_scale','weight_scale',('bx','K128_loop')),('load_weight_zero','weight_zero',('bx','K128_loop')),('store_output','output',('by','bx'))]}
    else:raise ValueError('unsupported global cache sites')
    if len(sites)!=len(expected)or arch.l2_capacity<=0:raise ValueError('ambiguous cache sites')
    for site in sites:
        a=site.op.access
        if not isinstance(a,TileAccess)or(a.tensor,a.index_map.work_axes)!=expected[site.op.op_id]or a.payload_bytes!=a.executed_bytes or a.effective_allocation_bytes!=a.executed_bytes or a.effective_shape!=a.tile_shape:raise ValueError('invalid cache address/byte conservation')
    paths={s.path for s in sites};retained=tuple((p,a)for p,a in context.traffic_assumptions if p not in paths)
    if len(context.traffic_assumptions)-len(retained)!=len(sites):raise ValueError('missing explicit global override removal')
    return replace(options,cache='trace'),replace(context,traffic_assumptions=retained,label=context.label+'+gemm_tile_cache_v2')
