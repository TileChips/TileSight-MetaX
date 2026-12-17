"""Source-only facts for a closed immutable shared-read window.

This does not infer physical prefetch depth or latency. The downstream bulk
Load is an explicitly declared completion-domain approximation.
"""
import hashlib,json,itertools,math
from ..execution_ir.schema import encode,Expr

RULE='normalization.independent_read_phase/1'
ASSUMPTION='one logical immutable read window -> one official bulk Load completion domain; no physical prefetch-depth/occupancy certification; original numeric order/carry and all requested bytes retained'
def pin(ir):return hashlib.sha256(json.dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def integer(e):
 if not isinstance(e,Expr)or e.op!='const'or type(e.value)is not int:raise ValueError('nonliteral integer')
 return e.value
def value(e,env):
 if e.op=='const':return e.value
 if e.op=='symbol':return env[e.symbol]
 args=[value(x,env)for x in e.args]
 if e.op=='add':return args[0]+args[1]
 if e.op=='sub':return args[0]-args[1]
 if e.op=='mul':return args[0]*args[1]
 if e.op=='floordiv':return args[0]//args[1]
 if e.op=='mod':return args[0]%args[1]
 if e.op=='cast':return int(args[0])
 raise ValueError('nonaffine/read-dependent address')
def facts(bundle,ir):
 artifacts={a.id:a for a in bundle.artifacts}
 pins={k:hashlib.sha256(artifacts[k].payload.encode()).hexdigest()for k in ('llvm','tir','compile_input')}
 if any(pins[k]!=artifacts[k].receipt.sha256 for k in pins):raise ValueError('raw compiler payload pin')
 nodes={n.id:n for n in ir.nodes};domains={d.id:d for d in ir.domains};buffers={b.id:b for b in ir.buffers}
 parents={c:n.id for n in ir.nodes for c in n.children};flow=[]
 def visit(key):
  flow.append(key)
  for child in nodes[key].children:visit(child)
 for root in ir.stages[0].roots:visit(root)
 position={k:i for i,k in enumerate(flow)};plans=[];excluded=[]
 for loop in ir.nodes:
  if loop.kind!='for'or not loop.children:continue
  read=nodes[loop.children[0]]
  if read.kind!='read'or not read.address or read.address.space!='shared':continue
  try:
   if len(loop.children)<2 or any(nodes[x].kind!='math'for x in loop.children[1:]):raise ValueError('window contains nonmath side effect/control/second read')
   d=domains[loop.domain];n=integer(d.extent)
   if d.kind!='serial'or n<=1 or n>4096:raise ValueError('closed positive bounded source loop required')
   if len(read.buffer_reads)!=1 or len(read.buffer_writes)!=1:raise ValueError('ambiguous read binding')
   source=buffers[read.buffer_reads[0]];dest=buffers[read.buffer_writes[0]]
   if source.space!='shared'or dest.space!='private'or dest.alias_of or len(dest.shape)!=1 or integer(dest.shape[0])!=1:raise ValueError('not a unique scalar private read temporary')
   if source.storage_dtype!=dest.storage_dtype or dest.storage_dtype not in {'fp16','bf16','fp32'}:raise ValueError('read cannot hide conversion')
   width={'fp16':2,'bf16':2,'fp32':4}[dest.storage_dtype]
   if not read.destination_address or read.destination_address.buffer!=dest.id or read.destination_address.space!='private':raise ValueError('private destination missing')
   if any(x.op!='const'or x.value is not True for x in (read.address.mask,read.destination_address.mask)):raise ValueError('masked read not admitted')
   if integer(read.work.per_invocation)!=width or read.work.unit!='bytes' or tuple(read.work.domains).count(d.id)!=1 or read.work.incorporated_domains:raise ValueError('read work/domain not unique')
   other=[domains[x]for x in read.work.domains if x!=d.id]
   if any(x.kind not in {'threads','parallel_group'} or x.active is not None or integer(x.extent)<=0 for x in other):raise ValueError('unexpected outer domain')
   active=math.prod(integer(x.extent)for x in other)
   if active>math.prod(v.value for v in ir.stages[0].block):raise ValueError('active domain exceeds launch')
   if any(dest.id in nodes[x].buffer_writes or any(buffers[b].space=='shared'for b in nodes[x].buffer_reads+nodes[x].buffer_writes)for x in loop.children[1:]):raise ValueError('read temp rewritten or shared memory changed in numeric loop')
   if not any(x.kind=='carry'and x.loop==loop.id for x in ir.dependencies):raise ValueError('source accumulation carry missing')
   # No observable use of the scalar's final overwritten value is discarded.
   end=max(position[x]for x in loop.children)+1
   for key in flow[end:]:
    v=nodes[key]
    if v.expression and dest.id in v.buffer_reads:raise ValueError('scalar temporary used after its source loop')
    if dest.id in v.buffer_writes:break
   offsets=[];capacity=math.prod(integer(x)for x in source.shape)*width
   for ordinal,indices in enumerate(itertools.product(*(range(integer(x.extent))for x in other))):
    env={x.iterator:k for x,k in zip(other,indices)}
    for k in range(n):
     env[d.iterator]=k;offset=value(read.address.byte_offset,env)
     if type(offset)is not int or offset<0 or offset+width>capacity or offset%width:raise ValueError('source address outside admitted byte storage')
     if value(read.destination_address.byte_offset,env)!=0 or any(value(x,env)!=0 for x in read.destination_address.indices):raise ValueError('destination is not source scalar slot0')
     offsets.append((ordinal,k,offset))
   if len({x[2]for x in offsets})!=len(offsets):raise ValueError('duplicated source requests need a separate broadcast policy')
   plans.append({'loop':loop.id,'read':read.id,'domain':d.id,'iterator':d.iterator,'trip_count':n,
     'destination_buffer':dest.id,'element_bytes':width,'active_lanes':active,'total_bytes':width*active*n,
     'source_offset_set_sha256':hashlib.sha256(json.dumps(offsets,separators=(',',':')).encode()).hexdigest(),
     'math_nodes':list(loop.children[1:]),'carry_ids':[x.id for x in ir.dependencies if x.kind=='carry'and x.loop==loop.id]})
  except(ValueError,KeyError,TypeError)as error:excluded.append({'loop':loop.id,'reason':str(error)})
 return {'schema':RULE,'source_IR_sha256':pin(ir),'compiler_sha256':pins,'plans':plans,'exclusions':excluded,'assumption':ASSUMPTION}
