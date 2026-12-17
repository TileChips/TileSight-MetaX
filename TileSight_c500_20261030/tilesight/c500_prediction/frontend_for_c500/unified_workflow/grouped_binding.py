"""Runtime-only cache configuration for source-bound original Grouped NN."""
from dataclasses import replace
from tilesight.modeling.program.contract import Load,Store,TileAccess


def cache_configuration(program,arch,options,context):
    if len(program.launches)!=1:raise ValueError('one grouped launch')
    meta=dict(program.launches[0].metadata)
    if meta.get('grouped_binding')!='c500.grouped.bound-input/1'or meta.get('cache_channel')!='c500.grouped.tile-cache/1':raise ValueError('unregistered grouped cache binding')
    expected={'read_prefix_size':('batch_sizes',('prefix_loop',),512.,4.),'load_group_offset':('batch_offsets',('expert',),512.,4.),
        'load_group_size':('batch_sizes',('expert',),512.,4.),'prefetch_B0':('public_b',('expert','n'),8192.,8192.),
        'prefetch_B_next':('public_b',('expert','n','pipeline_main_loop'),8192.,8192.),
        'load_A_0':('public_a',('expert','m','pipeline_main_loop'),8192.,8192.),'load_A_1':('public_a',('expert','m'),8192.,8192.),
        'store_output':('C',('expert','m','n'),32768.,32768.)}
    seen=set();paths=set()
    for site in program.op_sites():
        op=site.op
        if not isinstance(op,(Load,Store))or'global'not in(op.source,op.destination):continue
        if op.op_id not in expected or op.op_id in seen or not isinstance(op.access,TileAccess):raise ValueError('unregistered/duplicate global grouped site')
        tensor,key,issued,unique=expected[op.op_id];a=op.access
        if(a.tensor,a.index_map.work_axes,a.executed_bytes,a.payload_bytes,a.effective_allocation_bytes)!=(tensor,key,issued,unique,unique):raise ValueError('grouped address/issued/unique bytes changed')
        seen.add(op.op_id);paths.add(site.path)
    if seen!=set(expected)or arch.l2_capacity<=0:raise ValueError('grouped cache inputs incomplete')
    keep=tuple((p,a)for p,a in context.traffic_assumptions if p not in paths)
    if len(context.traffic_assumptions)-len(keep)!=8:raise ValueError('eight global overrides required')
    return replace(options,cache='trace'),replace(context,traffic_assumptions=keep,label=context.label+'+grouped_bound_cache_v1')
