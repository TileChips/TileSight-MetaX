"""Consume explicitly tagged TileAccess; remove only their global DDR overrides."""
from dataclasses import replace
from tilesight.modeling.program.contract import Load,Store,TileAccess
RULE='c500.reduction.tile-cache/1'
def cache_configuration(program,arch,options,context):
 if len(program.launches)!=1 or dict(program.launches[0].metadata).get('cache_channel')!=RULE:raise ValueError('unknown reduction cache channel')
 paths=set();seen=set()
 for site in program.op_sites():
  op=site.op
  if not isinstance(op,(Load,Store))or'global'not in(op.source,op.destination):continue
  a=op.access
  if not isinstance(a,TileAccess)or op.op_id in seen or a.access_id!=op.op_id:raise ValueError('missing or duplicate global access')
  if a.executed_bytes!=a.payload_bytes or a.effective_allocation_bytes!=a.executed_bytes or a.effective_shape!=a.tile_shape:raise ValueError('request/allocated bytes mismatch')
  if not a.index_map.work_axes or a.index_map.work_axes[0]!='bx':raise ValueError('row identity missing')
  paths.add(site.path);seen.add(op.op_id)
 if not 2<=len(seen)<=4 or float(arch.l2_capacity)<=0:raise ValueError('incomplete cache channel')
 assumptions=tuple((path,v)for path,v in context.traffic_assumptions if path not in paths)
 if len(context.traffic_assumptions)-len(assumptions)!=len(paths):raise ValueError('explicit global override coverage mismatch')
 return replace(options,cache='trace'),replace(context,traffic_assumptions=assumptions,label=context.label+'+reduction_tile_cache_v1')
