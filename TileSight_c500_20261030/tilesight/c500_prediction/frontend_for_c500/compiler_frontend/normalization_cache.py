"""Source-IR-only row/channel tile identities; no timing or cache constants."""
import hashlib,json,math
from ..execution_ir.schema import encode
RULE='c500.normalization.tile-cache/1'
def literal(e):
 if e.op!='const' or type(e.value)is not int or e.value<=0:raise ValueError('positive static extent required')
 return e.value
def make_cache_plan(ir):
 if len(ir.stages)!=1:raise ValueError('one stage required')
 stage=ir.stages[0];buffers={b.id:b for b in ir.buffers};nodes={n.id:n for n in ir.nodes};domains={d.id:d for d in ir.domains}
 global_buffers={k:b for k,b in buffers.items()if b.space=='global'}
 if 'weight'not in global_buffers:raise ValueError('channel weight required')
 shape=tuple(literal(e)for e in buffers['x'].shape)
 if len(shape)!=2:raise ValueError('dense row input required')
 rows,cols=shape;grid=tuple(e.value for e in stage.grid);block=tuple(e.value for e in stage.block)
 if any(type(v)is not int or v<=0 for v in grid+block):raise ValueError('literal launch required')
 if grid!=(rows,1,1)or block!=(128,1,1):raise ValueError('one row per128-thread CTA required')
 for name,b in global_buffers.items():
  bs=tuple(literal(e)for e in b.shape);stride=tuple(literal(e)for e in b.strides)
  if b.alias_of is not None or b.byte_offset is not None or b.storage_dtype not in('fp16','bf16'):raise ValueError('distinct dense half storage required')
  if bs not in((cols,),shape)or stride!=((1,)if len(bs)==1 else(cols,1)):raise ValueError('row or channel storage required')
 ancestry={}
 def walk(ident,loops):
  n=nodes[ident]
  if ident in ancestry:raise ValueError('ambiguous source node ownership')
  ancestry[ident]=loops
  nextloops=loops+((ident,)if n.kind=='for'else())
  for child in n.children:walk(child,nextloops)
 for root in stage.roots:walk(root,())
 accesses={}
 for n in ir.nodes:
  a=n.destination_address if n.kind=='write'else n.address
  if a is None or a.space!='global':continue
  if a.mask.op!='const'or a.mask.value is not True or n.condition is not None:raise ValueError('unproved global predicate')
  if n.work is None or n.work.unit!='bytes'or n.work.incorporated_domains:raise ValueError('closed issued bytes required')
  serial=ancestry[n.id]
  if len(serial)>1:raise ValueError('multiple source tile loops unsupported')
  trips=math.prod(literal(domains[nodes[x].domain].extent)for x in serial)
  executed=literal(n.work.actual_executions);width=literal(n.work.per_invocation)
  if executed!=math.prod(literal(domains[x].extent)for x in n.work.domains)or width!=16:raise ValueError('source vector domain mismatch')
  if cols%trips or executed*width!=cols*2:raise ValueError('incomplete or repeated source row')
  tensor=a.buffer;b=global_buffers[tensor];is_channel=len(b.shape)==1;tile_cols=cols//trips
  axes=tuple(serial)if is_channel else('bx',)+tuple(serial)
  accesses[n.id]={'tensor':tensor,'work_axes':list(axes),'tile_shape':[tile_cols]if is_channel else[1,tile_cols],
   'valid_shape':[tile_cols]if is_channel else[1,tile_cols],'tensor_shape':[literal(e)for e in b.shape],
   'element_bytes':2.,'transaction_bytes':float(tile_cols*2),'allocation_bytes':float(tile_cols*2),'access_id':n.id,
   'address':encode(a),'work':encode(n.work),'sources':encode(n.sources),'serial_loop_ids':list(serial),
   'source_loop_trips':trips,'channel_reused_across_rows':is_channel}
 if {s['tensor']for s in accesses.values()}!=set(global_buffers)or not 3<=len(accesses)<=6:raise ValueError('global site coverage')
 return {'schema':RULE,'source_ir_sha256':hashlib.sha256(json.dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest(),
  'rows':rows,'cols':cols,'grid':list(grid),'block':list(block),'accesses':accesses,'original_only':True,'numeric_cost_changes':False,
  'assumptions':'tile-atomic identities, logical request bytes; inherited official cache trace cold-start/static scheduling, no physical line/set certification'}
