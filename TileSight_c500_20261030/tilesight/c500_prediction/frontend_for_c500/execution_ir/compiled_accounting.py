"""Pure typed graph facts for explicit experimental accounting projections.

No files, costs, target runtimes, prediction results, or operator-name routing.
Unknown coordinate/data predicates retain both CFG successors.
"""
import re,json,hashlib,math
from dataclasses import replace,fields,is_dataclass
from .schema import Expr,Unknown,Node,Domain,Alignment,encode

def digest(ir):return hashlib.sha256(json.dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def const(v,dtype='i64'):return Expr('const',dtype,value=v)
def extent(x):
 if not isinstance(x,Expr)or x.op!='const'or type(x.value)!=int or x.value<=0:raise ValueError('positive literal extent required')
 return x.value

def lane_masks(fn,threads):
 """Exhaustive thread-id reachability; loop/data/block-id values stay unknown."""
 if type(threads)!=int or not 0<threads<=1024:raise ValueError('unsupported thread domain')
 defs={i.result:i for i in fn.instructions if i.result};by={b:[]for b in fn.blocks}
 for i in fn.instructions:by[i.block].append(i)
 if any(not v or v[-1].opcode not in {'br','ret','unreachable'}for v in by.values()):raise ValueError('complete native CFG required')
 masks={b:0 for b in fn.blocks}
 for tx in range(threads):
  cache={};active=set()
  def val(token):
   token=token.strip()
   if token in {'true','false'}:return int(token=='true')
   if re.fullmatch(r'-?\d+',token):return int(token)
   if not token.startswith('%'):return None
   key=token[1:]
   if key in cache:return cache[key]
   if key in active or key not in defs:return None
   active.add(key);i=defs[key];body=i.expression_syntax.split(' = ',1)[-1];out=None
   if i.opcode=='call'and i.callees==('llvm.mxc.thread.id.x',):out=tx
   elif i.opcode in {'add','sub','mul','shl','lshr','ashr','and','or','xor','udiv','urem'}:
    m=re.fullmatch(r'\w+((?: nuw| nsw| exact| disjoint)*) i(1|8|16|32|64) ([^,]+), (.+)',body)
    if m:
     bits=int(m[2]);mod=1<<bits;a=val(m[3]);b=val(m[4])
     if a is not None and b is not None:
      a%=mod;b%=mod;sign=lambda x:x-mod if x>=mod//2 else x
      try:
       raw={'add':lambda:a+b,'sub':lambda:a-b,'mul':lambda:a*b,'shl':lambda:a<<b if b<bits else None,'lshr':lambda:a>>b if b<bits else None,'ashr':lambda:sign(a)>>b if b<bits else None,'and':lambda:a&b,'or':lambda:a|b,'xor':lambda:a^b,'udiv':lambda:a//b if b else None,'urem':lambda:a%b if b else None}[i.opcode]()
       if raw is not None:
        safe=True
        if 'nuw'in m[1]and i.opcode in {'add','sub','mul','shl'}:safe=0<=raw<mod
        if 'nsw'in m[1]and i.opcode in {'add','sub','mul','shl'}:
         signed={'add':lambda:sign(a)+sign(b),'sub':lambda:sign(a)-sign(b),'mul':lambda:sign(a)*sign(b),'shl':lambda:sign(a)<<b}[i.opcode]();safe=safe and -mod//2<=signed<mod//2
        if safe:out=raw%mod
      except(ZeroDivisionError,OverflowError,ValueError):pass
   elif i.opcode in {'zext','sext','trunc'}:
    m=re.fullmatch(r'(zext|sext|trunc)(?: nneg)? i(1|8|16|32|64) ([^ ]+) to i(1|8|16|32|64)',body)
    if m:
     a=val(m[3]);bits=int(m[2]);to=int(m[4])
     if a is not None:
      a%=1<<bits
      if m[1]=='sext'and a>=(1<<(bits-1)):a-=1<<bits
      out=a%(1<<to)
   elif i.opcode=='icmp':
    m=re.fullmatch(r'icmp(?: samesign)? (eq|ne|ult|ule|ugt|uge|slt|sle|sgt|sge) i(1|8|16|32|64) ([^,]+), (.+)',body)
    if m:
     a=val(m[3]);b=val(m[4]);mod=1<<int(m[2])
     if a is not None and b is not None:
      a%=mod;b%=mod
      if m[1].startswith('s'):a=a-mod if a>=mod//2 else a;b=b-mod if b>=mod//2 else b
      out=int({'eq':a==b,'ne':a!=b,'ult':a<b,'ule':a<=b,'ugt':a>b,'uge':a>=b,'slt':a<b,'sle':a<=b,'sgt':a>b,'sge':a>=b}[m[1]])
   active.remove(key);cache[key]=out;return out
  reached=set();todo=[fn.blocks[0]]
  while todo:
   b=todo.pop()
   if b in reached:continue
   reached.add(b);masks[b]|=1<<tx;i=by[b][-1]
   if len(i.successors)==2:
    m=re.fullmatch(r'br i1 (%[\w.$-]+|true|false), label %[\w.$-]+, label %[\w.$-]+',i.expression_syntax)
    x=val(m[1])if m else None;todo.extend(i.successors if x is None else(i.successors[0]if x else i.successors[1],))
   else:todo.extend(i.successors)
 return masks

def value_store_groups(fn,masks):
 """Value SSA closures of formal global stores, grouped by proved lane masks."""
 defs={i.result:i for i in fn.instructions if i.result};params=set(fn.parameters)
 def root(k,seen=()):
  if k in params:return k
  if k in seen or k not in defs:return None
  i=defs[k]
  if i.opcode in {'getelementptr','addrspacecast','bitcast'}and i.operands:return root(i.operands[0],seen+(k,))
  return None
 groups={}
 for i in fn.instructions:
  if i.opcode=='store'and len(i.operands)>=2 and root(i.operands[-1])is not None:
   mask=masks[i.block]
   if mask:groups.setdefault(mask,[]).append(i)
 out=[];owned=set()
 for mask,stores in groups.items():
  seen=set()
  def visit(k):
   if k in seen or k in owned or k not in defs:return
   i=defs[k];seen.add(k)
   if i.opcode!='load':
    for s in i.operands:visit(s)
  for i in stores:visit(i.operands[0])
  out.append({'mask':mask,'participants':mask.bit_count(),'stores':tuple(i.id for i in stores),'instructions':tuple(i for i in fn.instructions if i.result in seen),'source_results':tuple(seen)})
  owned|=seen
 return tuple(out)

def eval_expr(e,env):
 if e.op=='const':return e.value
 if e.op=='symbol':return env[e.symbol]
 v=[eval_expr(x,env)for x in e.args]
 if e.op=='add':return sum(v)
 if e.op=='mul':return math.prod(v)
 if e.op=='sub':return v[0]-v[1]
 if e.op=='floordiv':return v[0]//v[1]
 if e.op=='mod':return v[0]%v[1]
 if e.op=='lt':return v[0]<v[1]
 if e.op=='le':return v[0]<=v[1]
 if e.op=='and':return all(v)
 if e.op=='or':return any(v)
 if e.op=='ge':return v[0]>=v[1]
 if e.op=='gt':return v[0]>v[1]
 if e.op=='eq':return v[0]==v[1]
 if e.op=='cast':return v[0]
 raise ValueError('unregistered closed expression '+e.op)

def _sub(x,iterator,k):
 if isinstance(x,Expr)and x.op=='symbol'and x.symbol==iterator:return const(k,x.dtype)
 if isinstance(x,tuple):return tuple(_sub(v,iterator,k)for v in x)
 if is_dataclass(x):return replace(x,**{f.name:_sub(getattr(x,f.name),iterator,k)for f in fields(x)})
 return x

def split_output_chunks(ir):
 """Unroll proved lane chunks; preserve widths and real 128/16 participation."""
 ns={n.id:n for n in ir.nodes};ds={d.id:d for d in ir.domains};threads=math.prod(x.value for x in ir.stages[0].block);specs=[];out=ir
 for loop in ir.nodes:
  if loop.kind!='for'or len(loop.children)!=1:continue
  d=ds[loop.domain];trip=extent(d.extent)
  if trip>16:continue
  guard=ns[loop.children[0]]
  if guard.kind!='if'or not guard.condition:continue
  ids=[]
  def walk(k):
   ids.append(k)
   for z in ns[k].children:walk(z)
  walk(guard.id);members=[ns[k]for k in ids];groups={did for n in members if n.work for did in n.work.domains if ds[did].kind=='parallel_group'}
  if len(groups)!=1:continue
  group=ds[next(iter(groups))];total=extent(group.extent)
  if not threads<total<=threads*trip or (total+threads-1)//threads!=trip:continue
  if any(loop.domain in n.work.domains for n in members if n.work):continue
  try:
   truth=[[bool(eval_expr(guard.condition,{d.iterator:k,'tx':t}))for t in range(threads)]for k in range(trip)]
  except(KeyError,ValueError,TypeError):continue
  counts=[sum(v)for v in truth]
  if counts!=[min(threads,total-k*threads)for k in range(trip)]or any(truth[k][t]!=(k*threads+t<total)for k in range(trip)for t in range(threads)):continue
  # Closed real output group, one current source schedule; all descendants cloned.
  cloned=[];newdomains=[];mapping={};newdeps=[];original_ids=set(ids)
  for k,count in enumerate(counts):
   rename={x:x+'__chunk'+str(k)for x in ids};mapping[k]=rename;gid=group.id+'__chunk'+str(k);newdomains.append(replace(group,id=gid,extent=const(count),participation='proved active native chunk; literal schedule unrolled'))
   for n in members:
    v=_sub(n,d.iterator,k);work=replace(v.work,domains=tuple(gid if q==group.id else q for q in v.work.domains))if v.work else None
    cloned.append(replace(v,id=rename[n.id],children=tuple(rename[q]for q in n.children),work=work))
   for dep in ir.dependencies:
    if dep.source in original_ids or dep.target in original_ids:
     if dep.source not in original_ids or dep.target not in original_ids:raise ValueError('chunk has external SSA edge')
     newdeps.append(replace(dep,id=dep.id+'__chunk'+str(k),source=rename[dep.source],target=rename[dep.target],loop=rename.get(dep.loop,dep.loop)))
  kept=[replace(n,kind='sequence',domain=None,children=tuple(mapping[k][guard.id]for k in range(trip)))if n.id==loop.id else n for n in out.nodes if n.id not in original_ids]
  deps=tuple(d for d in out.dependencies if d.source not in original_ids and d.target not in original_ids)+tuple(newdeps)
  links=tuple(replace(a,nodes=tuple(z for n in a.nodes for z in([mapping[k][n]for k in range(trip)]if n in original_ids else[n])))for a in out.alignments)
  if out.coverage:raise ValueError('chunk projection refuses pre-existing macro coverage')
  out=replace(out,nodes=tuple(kept+cloned),domains=out.domains+tuple(newdomains),dependencies=deps,alignments=links)
  specs.append({'loop':loop.id,'guard':guard.id,'iterator':d.iterator,'logical_output_domain':group.id,'total_outputs':total,'threads':threads,'chunk_counts':counts,'cloned_nodes':mapping,'source_nodes':ids})
 return out,tuple(specs)

def closed_output_regions(ir):
 ns={n.id:n for n in ir.nodes};ds={d.id:d for d in ir.domains};bs={b.id:b for b in ir.buffers};candidates=[]
 def inspect(k):
  n=ns[k]
  if n.kind=='math':return[n.id],[]
  if n.kind in {'read','write','phi'}:return[],[n.id]if n.kind=='write'and n.destination_address and bs[n.destination_address.buffer].space=='global'else[]
  if n.kind not in {'sequence','for'}:raise ValueError('region crosses control/synchronization')
  vals=[];stores=[]
  for c in n.children:
   a,b=inspect(c);vals+=a;stores+=b
  return vals,stores
 for n in ir.nodes:
  if n.kind not in {'sequence','parallel','if'}:continue
  try:
   vals=[];stores=[]
   for c in n.children:
    a,b=inspect(c);vals+=a;stores+=b
   if not vals or not stores:continue
   # A cost region may start at loads or its own initialized values, never
   # silently consume a computed value from an outside math phase.
   inside_writes={b for k in vals for b in ns[k].buffer_writes}
   incoming={b for k in vals for b in ns[k].buffer_reads if b not in inside_writes}
   if any(n.kind=='math'and n.id not in vals and set(n.buffer_writes)&incoming for n in ir.nodes):continue
   domains={tuple(d for d in ns[k].work.domains if ds[d].kind!='serial')for k in vals}
   if len(domains)!=1:continue
   nonserial=next(iter(domains));count=math.prod(extent(ds[x].extent)for x in nonserial)
   candidates.append({'parent':n.id,'members':tuple(vals),'stores':tuple(stores),'domains':nonserial,'participants':count})
  except(ValueError,AttributeError):continue
 # Keep the outermost complete eligible region, never nest/charge twice.
 return tuple(c for c in candidates if not any(set(c['members'])<set(other['members'])for other in candidates)and not any(c['members']==other['members']and c['parent']in ns[other['parent']].children for other in candidates))

def matrix_read_pairs(ir):
 ns={n.id:n for n in ir.nodes};bs={b.id:b for b in ir.buffers};ds={d.id:d for d in ir.domains};out=[]
 def leaf(k):
  n=ns[k]
  if n.kind=='read':return n
  if n.kind=='vector'and ds[n.domain].kind=='vector'and len(n.children)==1:return leaf(n.children[0])
  return None
 for p in ir.nodes:
  for j in range(len(p.children)-2):
   a,b,m=(ns[k]for k in p.children[j:j+3]);first,second=leaf(a.id),leaf(b.id)
   if not first or not second or not m.matrix:continue
   pair=[first,second]
   if any(n.condition or n.primitive_work or not n.address or not n.destination_address or n.address.space!='shared'or n.destination_address.space!='private'for n in pair):continue
   if any(n.address.mask.op!='const'or n.address.mask.value is not True or n.destination_address.mask.op!='const'or n.destination_address.mask.value is not True for n in pair):continue
   if first.destination_address.buffer==second.destination_address.buffer:continue
   if not{n.destination_address.buffer for n in pair}<=set(m.buffer_reads):continue
   if any(n.address.buffer in m.buffer_writes for n in pair):continue
   if first.address.buffer==second.address.buffer:continue
   out.append({'id':m.id+'__operand_phase','nodes':(first.id,second.id),'parent':p.id,'matrix':m.id,'wrappers':(a.id,b.id),'rule':'memory.matrix_operand_phase/1'})
 return tuple(out)
