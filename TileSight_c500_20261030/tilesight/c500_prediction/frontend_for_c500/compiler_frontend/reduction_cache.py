"""IR-only complete dense byte intervals for original row reductions.

Disjoint partial-row views keep separate names. Repeated complete passes use
the same backing tensor and coordinate values, regardless of phase loop names.
No timing, cache capacity, hit rate, or result is accepted by this adapter.
"""
import hashlib,itertools,json,math,operator
from ..execution_ir.schema import encode
RULE='c500.reduction.tile-cache/1'
OPS={'add':operator.add,'sub':operator.sub,'mul':operator.mul,'floordiv':operator.floordiv,'mod':operator.mod,'shift_right':operator.rshift,'shift_left':operator.lshift,'bit_and':operator.and_,'bit_or':operator.or_}
def value(e,env):
 if e.op=='const':return e.value
 if e.op=='symbol':return env[e.symbol]
 if e.op not in OPS or len(e.args)!=2:raise ValueError('unsupported static address')
 return OPS[e.op](*(value(x,env)for x in e.args))
def make_cache_plan(ir):
 if len(ir.stages)!=1:raise ValueError('single kernel required')
 stage=ir.stages[0];buffers={b.id:b for b in ir.buffers};nodes={n.id:n for n in ir.nodes};domains={d.id:d for d in ir.domains}
 if 'x'not in buffers or len(buffers['x'].shape)!=2:raise ValueError('row input required')
 rows,cols=(e.value for e in buffers['x'].shape);grid=[v.value for v in stage.grid];block=[v.value for v in stage.block]
 if grid!=[rows,1,1]or block!=[256,1,1]:raise ValueError('original256-thread row domain required')
 ancestors={}
 def walk(k,serial):
  if k in ancestors:raise ValueError('ambiguous node ownership')
  n=nodes[k];ancestors[k]=serial
  more=serial+((k,)if n.kind=='for'and domains[n.domain].kind=='serial'else())
  for c in n.children:walk(c,more)
 for k in stage.roots:walk(k,())
 accesses={}
 for n in ir.nodes:
  a=n.destination_address if n.kind=='write'else n.address
  if a is None or a.space!='global':continue
  b=buffers[a.buffer];shape=[e.value for e in b.shape];strides=[e.value for e in b.strides]
  root=b.id
  if b.alias_of is not None:
   rb=buffers[b.alias_of]
   if b.alias_of!='public_'+b.id or b.byte_offset is None or b.byte_offset.op!='const' or b.byte_offset.value!=0 or rb.alias_of is not None or rb.byte_offset is not None or math.prod(e.value for e in rb.shape)!=math.prod(e.value for e in b.shape) or [e.value for e in rb.strides]!=[math.prod(e.value for e in rb.shape[k+1:])for k in range(len(rb.shape))] or rb.storage_dtype!=b.storage_dtype:raise ValueError('unproved root storage alias')
   root=rb.id
  elif b.byte_offset is not None:raise ValueError('unproved byte offset')
  if b.storage_dtype not in ('fp16','bf16'):raise ValueError('half storage required')
  if shape not in ([rows,cols],[rows])or strides!=([cols,1]if len(shape)==2 else[1]):raise ValueError('dense row storage required')
  if a.mask.op!='const'or a.mask.value is not True or n.condition is not None:raise ValueError('unproved predicate')
  w=n.work
  if w is None or w.unit!='bytes'or w.incorporated_domains:raise ValueError('explicit logical request bytes required')
  loops=ancestors[n.id]
  if len(loops)>1:raise ValueError('nested serial access outside domain')
  trips=math.prod(domains[nodes[k].domain].extent.value for k in loops)
  ds=[domains[k]for k in w.domains if domains[k].kind!='serial'];env={'bx':0}
  for k in loops:env[domains[nodes[k].domain].iterator]=0
  covered=[]
  for coords in itertools.product(*(range(d.extent.value)for d in ds)):
   local={**env,**dict(zip((d.iterator for d in ds),coords))};offset=value(a.byte_offset,local)
   covered.extend(range(offset,offset+w.per_invocation.value))
  if not covered or len(set(covered))!=len(covered):raise ValueError('overlap or empty local address set')
  lo,hi=min(covered),max(covered)+1;nbytes=len(covered)
  if hi-lo!=nbytes or nbytes*trips!=w.actual_executions.value*w.per_invocation.value:raise ValueError('noncontiguous or byte-domain mismatch')
  if len(shape)==1:
   if (lo,hi,trips)!=(0,2,1):raise ValueError('non-scalar reduction output')
   tensor=root;axes=['bx'];tile=[1];tensor_shape=shape
  else:
   full=lo==0 and nbytes*trips==cols*2
   if not full and trips!=1:raise ValueError('partial row repeated loop requires explicit affine identity')
   tensor=root if full else root+'__byte_segment_'+str(lo)
   axes=['bx']+[k for k in loops if domains[nodes[k].domain].extent.value>1]
   tile=[1,nbytes//2];tensor_shape=shape if full else[rows,nbytes//2]
  accesses[n.id]={'tensor':tensor,'backing_buffer':root,'work_axes':axes,'tile_shape':tile,'valid_shape':tile,'tensor_shape':tensor_shape,'element_bytes':2.,'transaction_bytes':float(nbytes),'allocation_bytes':float(nbytes),'access_id':n.id,
   'source_loop_trips':trips,'serial_loop_ids':list(loops),'byte_start_at_row0_tile0':lo,'byte_extent':nbytes,'physical_row_stride_bytes':(cols*2 if len(shape)==2 else 2),'address':encode(a),'work':encode(w),'sources':encode(n.sources)}
 if not 2<=len(accesses)<=4:raise ValueError('global site coverage outside domain')
 return {'schema':RULE,'source_ir_sha256':hashlib.sha256(json.dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest(),'rows':rows,'cols':cols,'grid':grid,'block':block,'accesses':accesses,'original_only':True,'numeric_cost_changes':False,
  'assumptions':'official tile-atomic cold/static SDCM; disjoint physical byte segments use explicit view IDs, no physical line/set/hit certification'}
