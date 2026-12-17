"""Opt-in cache configuration, standard library and official TS only."""
from dataclasses import replace
from tilesight.modeling.program.contract import Load,Store,TileAccess,move_executed_bytes
RULE='c500.conv.source-packet-cache/1'
def cache_configuration(program,arch,options,context):
    if len(program.launches)!=1 or dict(program.launches[0].metadata).get('cache_channel')!=RULE or arch.l2_capacity<=0:raise ValueError('unregistered Conv cache channel')
    sites=[s for s in program.op_sites()if isinstance(s.op,(Load,Store))and 'global'in(s.op.source,s.op.destination)and move_executed_bytes(s.op)>0]
    for s in sites:
        a=s.op.access
        if not isinstance(a,TileAccess)or a.access_id!=s.op.op_id or a.payload_bytes!=a.executed_bytes or a.effective_allocation_bytes!=a.executed_bytes:raise ValueError('source packet bytes/identity drift')
    paths={s.path for s in sites};retained=tuple((p,a)for p,a in context.traffic_assumptions if p not in paths)
    if len(context.traffic_assumptions)-len(retained)!=len(sites):raise ValueError('incomplete explicit global override removal')
    return replace(options,cache='trace'),replace(context,traffic_assumptions=retained,label=context.label+'+conv_source_packet_cache_v1')
