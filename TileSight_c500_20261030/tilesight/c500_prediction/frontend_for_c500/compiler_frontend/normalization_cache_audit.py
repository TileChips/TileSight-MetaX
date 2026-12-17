"""Independent source-address and whole-Program audit; no producer/builder import."""
import ast,hashlib,itertools,json,math,operator,re
from dataclasses import replace
RULE='c500.normalization.tile-cache/1'
OPS={'add':operator.add,'mul':operator.mul,'sub':operator.sub,'floordiv':operator.floordiv,'shift_right':operator.rshift,'shift_left':operator.lshift,'bit_and':operator.and_,'bit_or':operator.or_,'mod':operator.mod}
def _value(e,env):
 if e.op=='const':return e.value
 if e.op=='symbol':return env[e.symbol]
 if e.op not in OPS or len(e.args)!=2:raise ValueError('unproved IR address expression')
 return OPS[e.op](*(_value(x,env)for x in e.args))
def _symbols(e):return ({e.symbol}if e.op=='symbol'else set()).union(*(_symbols(x)for x in e.args))
def _row_coefficient(e):
 if 'bx'not in _symbols(e):return 0
 if e.op=='symbol'and e.symbol=='bx':return 1
 if e.op in('add','sub'):return _row_coefficient(e.args[0])+(1 if e.op=='add'else-1)*_row_coefficient(e.args[1])
 if e.op=='mul':
  for a,b in (e.args,e.args[::-1]):
   if a.op=='const'and type(a.value)is int:return a.value*_row_coefficient(b)
 raise ValueError('nonaffine row offset')
def _llvm_review(text,tensors):
 m=re.search(r'^define[^\n]*@main_kernel\([^\n]*\)[^\n]*\{\n',text,re.M)
 if not m:raise ValueError('LLVM core symbol not unique')
 end=text.find('\n}',m.end());body=text[m.end():end];header=m.group();defs={}
 for line in body.splitlines():
  a=re.match(r'\s*(%[-\w.]+)\s*=\s*(.*)',line)
  if a:defs[a.group(1)]=a.group(2)
 def reachable(name):
  visited=set();todo=[name]
  while todo:
   v=todo.pop()
   if v in visited or v not in defs:continue
   visited.add(v);todo.extend(re.findall(r'%[-\w.]+',defs[v]))
  return visited
 rows=[]
 for tensor,is_channel in tensors.items():
  arg=re.search(r'[^,()]*(?:ptr addrspace\(\d+\))[^,]*%'+re.escape(tensor)+r'(?:\.coerce)?(?=[,)])',header)
  if not arg or 'noalias'not in arg.group():raise ValueError('LLVM noalias parameter missing '+tensor)
  geps=[]
  for name,rhs in defs.items():
   g=re.search(r'getelementptr[^\n]*ptr addrspace\(\d+\) %'+re.escape(tensor)+r'(?:\.coerce)?, i64 (%[-\w.]+|\d+)',rhs)
   if not g:continue
   deps=reachable(g.group(1));ctas=[v for v in deps if any(k in defs[v]for k in ('ctaid','@llvm.mxc.block.id.x'))]
   if bool(ctas)==is_channel:raise ValueError('LLVM row dependence disagrees '+tensor)
   # No runtime tensor contents may select a row/channel tile index.
   if any(re.search(r'\bload\b',defs[v])for v in deps):raise ValueError('data-dependent LLVM address')
   geps.append({'ssa':name,'index':g.group(1),'CTA_dependent':bool(ctas),'reachable_integer_definitions':len(deps)})
  if not geps:raise ValueError('LLVM direct GEP evidence missing '+tensor)
  rows.append({'tensor':tensor,'noalias':True,'row_independent':is_channel,'GEPs':geps})
 return rows

def audit_cache_sources(bundle,ir,plan):
 from ..execution_ir.schema import encode
 expected_top={'schema','source_ir_sha256','rows','cols','grid','block','accesses','original_only','numeric_cost_changes','assumptions'}
 if set(plan)!=expected_top or plan['schema']!=RULE or plan['original_only']is not True or plan['numeric_cost_changes']is not False:raise ValueError('cache plan schema/hidden policy')
 pin=hashlib.sha256(json.dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest()
 if plan['source_ir_sha256']!=pin:raise ValueError('plan/IR identity')
 nodes={n.id:n for n in ir.nodes};domains={d.id:d for d in ir.domains};buffers={b.id:b for b in ir.buffers};stage=ir.stages[0]
 rows,cols=plan['rows'],plan['cols']
 if [v.value for v in stage.grid]!=plan['grid']or plan['grid']!=[rows,1,1]or [v.value for v in stage.block]!=plan['block']or plan['block']!=[128,1,1]:raise ValueError('launch mismatch')
 if [v.value for v in buffers['x'].shape]!=[rows,cols]:raise ValueError('row shape')
 sources={a:bundle.artifact(a).payload for a in('tir','compile_input','llvm')};maca=sources['compile_input'];tir=ast.parse(sources['tir'])
 # TIR parameter subscripts must not transitively depend on the block-row binding.
 rowvars={n.target.id for n in ast.walk(tir)if isinstance(n,ast.For)and isinstance(n.target,ast.Name)and isinstance(n.iter,ast.Call)and any(k.arg=='thread'and isinstance(k.value,ast.Constant)and k.value.value=='blockIdx.x'for k in n.iter.keywords)}
 definitions={}
 for n in ast.walk(tir):
  if isinstance(n,ast.Assign):
   for v in n.targets:
    if isinstance(v,ast.Name):definitions.setdefault(v.id,[]).append(n.value)
 def tir_names(expr):
  names={v.id for v in ast.walk(expr)if isinstance(v,ast.Name)};seen=set();todo=list(names)
  while todo:
   name=todo.pop()
   if name in seen:continue
   seen.add(name)
   for value in definitions.get(name,()):
    more={v.id for v in ast.walk(value)if isinstance(v,ast.Name)};names.update(more);todo.extend(more-seen)
  return names
 for tensor in('weight','bias'):
  if tensor not in buffers:continue
  subs=[n for n in ast.walk(tir)if isinstance(n,ast.Subscript)and isinstance(n.value,ast.Name)and n.value.id==tensor]
  if not subs or not rowvars or any(tir_names(n.slice)&rowvars for n in subs):raise ValueError('TIR channel indexed by row or absent')
 # Determine source lexical loops/predicates at each vector site independently.
 active=[];locations={}
 for number,line in enumerate(maca.splitlines(),1):
  lead=len(line)-len(line.lstrip());s=line.strip()
  for _ in range(len(s)-len(s.lstrip('}'))):
   if active:active.pop()
  for tensor in buffers:
   if buffers[tensor].space=='global'and ('*(uint4*)('+tensor+' + ')in line:
    if tensor in locations:raise ValueError('multiple source global vector sites')
    locations[tensor]=(line,tuple(active),number)
  opens=s.count('{')
  if opens:
   loop=re.search(r'for \(int (\w+) = 0; \1 < (\d+); \+\+\1\)',s)
   kind=('for',loop.group(1),int(loop.group(2)))if loop else('if',s)if s.startswith('if ')else('other',)
   active.extend([kind]*opens)
 # Existing source IR itself must have exactly the same reachable global sites.
 ancestors={}
 def visit(key,stack):
  if key in ancestors:raise ValueError('source node multiple parents')
  n=nodes[key];ancestors[key]=stack
  for child in n.children:visit(child,stack+((key,)if n.kind=='for'else()))
 for root in stage.roots:visit(root,())
 expected={n.id for n in ir.nodes if ((n.destination_address if n.kind=='write'else n.address)is not None and (n.destination_address if n.kind=='write'else n.address).space=='global')}
 if set(plan['accesses'])!=expected:raise ValueError('global site coverage')
 from .gemm_cache_audit import _raw_address,_eval
 evidence=[];tensors={}
 entry_keys={'tensor','work_axes','tile_shape','valid_shape','tensor_shape','element_bytes','transaction_bytes','allocation_bytes','access_id','address','work','sources','serial_loop_ids','source_loop_trips','channel_reused_across_rows'}
 for ident,spec in plan['accesses'].items():
  if set(spec)!=entry_keys:raise ValueError('hidden cache field')
  n=nodes[ident];addr=n.destination_address if n.kind=='write'else n.address;b=buffers[addr.buffer];tensor=b.id
  shape=[x.value for x in b.shape];channel=len(shape)==1;tensors[tensor]=channel
  if b.alias_of is not None or b.byte_offset is not None or b.storage_dtype not in('fp16','bf16')or shape!=([cols]if channel else[rows,cols])or [x.value for x in b.strides]!=([1]if channel else[cols,1]):raise ValueError('buffer alias/stride/type')
  if not re.search(r'__restrict__\s+'+re.escape(tensor)+r'\b',maca):raise ValueError('MACA distinct parameter missing')
  if addr.mask.op!='const'or addr.mask.value is not True or n.condition is not None:raise ValueError('IR mask/condition')
  loops=ancestors[ident];trips=math.prod(domains[nodes[x].domain].extent.value for x in loops)
  axes=list(loops)if channel else['bx']+list(loops);tile=[cols//trips]if channel else[1,cols//trips];nbytes=2*cols//trips
  wanted={'tensor':tensor,'work_axes':axes,'tile_shape':tile,'valid_shape':tile,'tensor_shape':shape,'element_bytes':2.,'transaction_bytes':float(nbytes),'allocation_bytes':float(nbytes),'access_id':ident,'address':encode(addr),'work':encode(n.work),'sources':encode(n.sources),'serial_loop_ids':list(loops),'source_loop_trips':trips,'channel_reused_across_rows':channel}
  if spec!=wanted:raise ValueError('cache mapping differs from independently derived source domains')
  if _row_coefficient(addr.byte_offset)!=(0 if channel else cols*2):raise ValueError('IR row coefficient')
  line,lexical,number=locations[tensor]
  if any(x[0]=='if'for x in lexical):raise ValueError('unproved source vector mask')
  raw=_raw_address(maca,tensor,'uint4');names={v.id for v in ast.walk(raw)if isinstance(v,ast.Name)};groupvars=names-{'bx','tx'}
  if len(groupvars)!=1:raise ValueError('one vector-group variable required')
  group=next(iter(groupvars));sourcebounds={x[1]:x[2]for x in lexical if x[0]=='for'}
  if sourcebounds.get(group)*128*8!=cols:raise ValueError('MACA loop range')
  workdomains=[domains[x]for x in n.work.domains];groups=[d for d in workdomains if d.kind!='threads']
  if len(groups)!=1 or groups[0].extent.value!=sourcebounds[group]or n.work.per_invocation.value!=16 or n.work.actual_executions.value!=128*sourcebounds[group]or n.work.incorporated_domains:raise ValueError('IR vector request domain')
  seen=[]
  for g in range(sourcebounds[group]):
   for tx in range(128):
    for row in(0,rows-1):
     rawaddr=_eval(raw,{'bx':row,'tx':tx,group:g});iraddr=_value(addr.byte_offset,{'bx':row,'tx':tx,groups[0].iterator:g})
     expected_base=(0 if channel else row*cols)+g*1024+tx*8
     if rawaddr!=expected_base or iraddr!=rawaddr*2:raise ValueError('MACA/IR exact vector address mismatch')
    seen.extend(g*1024+tx*8+v for v in range(8))
  if len(seen)!=len(set(seen))or set(seen)!=set(range(cols)):raise ValueError('address/mask coverage')
  evidence.append({'site':ident,'tensor':tensor,'MACA_line':number,'MACA_address':ast.unparse(raw),'TIR_channel_row_independent':channel,'row_coefficient_bytes':0 if channel else cols*2,'request_elements_per_CTA':len(seen),'tile_shape':tile,'work_axes':axes,'loop_trips':trips,'exact_full_row_bijection':True})
 if set(locations)!=set(tensors):raise ValueError('unmapped MACA global site')
 llvm=_llvm_review(sources['llvm'],tensors)
 return {'status':'pass','schema':RULE,'source_ir_sha256':pin,'source_sha256':hashlib.sha256(maca.encode()).hexdigest(),'source_hashes':{k:hashlib.sha256(v.encode()).hexdigest()for k,v in sources.items()},'sites':evidence,'LLVM_parameter_GEP_review':llvm,'physical_line_set_or_hit_rate_certified':False}

def audit_cache_program(original,candidate,plan):
 from tilesight import program_to_snapshot
 from tilesight.modeling.program.contract import Load,Store,Sequence,Loop
 old={s.path:s.op for s in original.op_sites()};new={s.path:s.op for s in candidate.op_sites()}
 if set(old)!=set(new):raise ValueError('operation paths changed')
 seen=set()
 for path,op in new.items():
  if isinstance(op,(Load,Store))and'global'in(op.source,op.destination):
   s=plan['accesses'][op.op_id];a=op.access
   if a is None or a.canonical()!={k:v for k,v in s.items()if k in('tensor','tile_shape','element_bytes','valid_shape','tensor_shape','transaction_bytes','allocation_bytes','access_id')}|{'index_map':{'kind':'projection','work_axes':s['work_axes']}}:raise ValueError('Program TileAccess mismatch')
   if old[path].bytes!=a.executed_bytes:raise ValueError('request bytes changed')
   if any(loop not in path.split('/')for loop in s['serial_loop_ids']):raise ValueError('loop identity outside true loop')
   seen.add(op.op_id)
  elif getattr(op,'access',None)!=getattr(old[path],'access',None):raise ValueError('non-global access changed')
 if seen!=set(plan['accesses']):raise ValueError('missing cache sites')
 def strip(n):
  if isinstance(n,(Load,Store))and n.op_id in seen:return replace(n,bytes=next(v.bytes for v in old.values()if v.op_id==n.op_id),access=None)
  if isinstance(n,Sequence):return replace(n,children=tuple(strip(c)for c in n.children))
  if isinstance(n,Loop):return replace(n,body=strip(n.body),prologue=strip(n.prologue),epilogue=strip(n.epilogue))
  return n
 l=candidate.launches[0];m=dict(l.metadata)
 if m.pop('cache_channel',None)!=RULE:raise ValueError('cache tag missing')
 restored=replace(candidate,launches=(replace(l,body=strip(l.body),metadata=m),))
 if program_to_snapshot(restored)!=program_to_snapshot(original):raise ValueError('non-cache Program changed')
 return {'status':'pass','sites':sorted(seen),'whole_program_unchanged_after_removing_access_and_opt_in':True,'math_dependency_sync_launch_resource_unchanged':True}
