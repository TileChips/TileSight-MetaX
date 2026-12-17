"""Independent physical byte-domain and complete Program cache audit.

No producer imports. Raw MACA vector requests and raw LLVM pointer/integer
chains are independently enumerated; qualified CFG induction proofs bind the
native address loops. Reuse is a byte-range equality, not a buffer-name test.
"""
import ast,collections,hashlib,itertools,json,math,operator,re
from dataclasses import replace
from ..execution_ir.schema import encode
RULE='c500.reduction.tile-cache/1'
OPS={'add':operator.add,'sub':operator.sub,'mul':operator.mul,'floordiv':operator.floordiv,'mod':operator.mod,'shift_right':operator.rshift,'shift_left':operator.lshift,'bit_and':operator.and_,'bit_or':operator.or_}
def val(e,env):
 if e.op=='const':return e.value
 if e.op=='symbol':return env[e.symbol]
 if e.op not in OPS or len(e.args)!=2:raise ValueError('unproved IR address expression')
 return OPS[e.op](*(val(x,env)for x in e.args))
def row_coefficient(e):
 if e.op=='const':return 0
 if e.op=='symbol':return int(e.symbol=='bx')
 if e.op in ('add','sub'):return row_coefficient(e.args[0])+(1 if e.op=='add'else -1)*row_coefficient(e.args[1])
 if e.op=='mul':
  for a,b in (e.args,e.args[::-1]):
   if a.op=='const':return a.value*row_coefficient(b)
 if all(row_coefficient(a)==0 for a in e.args):return 0
 raise ValueError('nonaffine row coordinate')
def parse_raw(text,tensors):
 """Lexical literal loops and actual external vector/scalar subscripts."""
 from .gemm_cache_audit import _eval
 active=[];sites=[]
 for number,line in enumerate(text.splitlines(),1):
  s=line.strip()
  for _ in range(len(s)-len(s.lstrip('}'))):
   if active:active.pop()
  for tensor in tensors:
   token='*(uint4*)('+tensor+' + '
   if token in line:
    start=line.index(token)+len(token);depth=0
    for pos in range(start,len(line)):
     c=line[pos]
     if c=='(':depth+=1
     elif c==')':
      if depth==0:break
      depth-=1
    expr=line[start:pos].replace('(int)blockIdx.x','bx').replace('(int)threadIdx.x','tx')
    a=ast.parse(expr.strip(),mode='eval').body
    write=line.index(token)<line.index(' = ')
    if any(x[0]=='if'for x in active):raise ValueError('conditional global vector request')
    sites.append({'tensor':tensor,'mode':'write'if write else'read','width':16,'expr':a,'loops':tuple(x for x in active if x[0]=='for'),'line':number,'predicate':'true'})
   else:
    m=re.search(r'\b'+re.escape(tensor)+r'\[([^;]+?)\] = ',line)
    if m:
     conditions=[x[1]for x in active if x[0]=='if']
     if conditions!=['if (((int)threadIdx.x) == 0) {']:raise ValueError('unproved scalar output activity')
     a=ast.parse(m[1].replace('(int)blockIdx.x','bx'),mode='eval').body
     sites.append({'tensor':tensor,'mode':'write','width':2,'expr':a,'loops':tuple(x for x in active if x[0]=='for'),'line':number,'predicate':'thread0'})
  opens=s.count('{')
  if opens:
   loop=re.search(r'for \(int (\w+) = (\d+); \1 < (\d+); \+\+\1\)',s)
   k=('for',loop[1],int(loop[2]),int(loop[3]))if loop else('if',s)if s.startswith('if ')else('other',)
   active.extend([k]*opens)
 result={};records=[]
 for site in sites:
  counter=result.setdefault((site['tensor'],site['mode']),collections.Counter());loops=site['loops'];xs=[]
  for coords in itertools.product(*(range(x[2],x[3])for x in loops)):
   env={'bx':0,**dict(zip((x[1]for x in loops),coords))}
   for tx in range(1 if site['predicate']=='thread0'else 256):
    e={**env,'tx':tx};offset=2*_eval(site['expr'],e);last=2*_eval(site['expr'],{**e,'bx':7})
    if last-offset!=7*(tensors[site['tensor']][1]*2 if len(tensors[site['tensor']])==2 else 2):raise ValueError('MACA row stride mismatch')
    xs.append(offset);counter.update(range(offset,offset+site['width']))
  records.append({'tensor':site['tensor'],'mode':site['mode'],'line':site['line'],'expression':ast.unparse(site['expr']),'loops':[list(x[1:])for x in loops],'predicate':site['predicate'],'request_width_bytes':site['width'],'requests_per_CTA':len(xs),'byte_start':min(xs),'byte_end':max(xs)+site['width']})
 if set(tensors)!={x['tensor']for x in sites}:raise ValueError('unmapped source external buffer')
 return result,records
def llvm_bytes(text,ir,tensors):
 from .native_loop_domains import prove_loop_domains
 from .parsers.static import split_args
 m=re.search(r'^define[^\n]*@main_kernel\([^\n]*\)[^\n]*\{\n',text,re.M)
 if not m:raise ValueError('LLVM kernel header missing')
 body=text[m.end():text.index('\n}',m.end())];defs={};line_numbers={};block='entry';blocks={}
 for number,line in enumerate(body.splitlines(),1):
  b=re.match(r'^([\w.$-]+):',line)
  if b:block=b[1]
  d=re.match(r'\s*(%[\w.$-]+)\s*=\s*(.*)',line)
  if d:defs[d[1]]=re.sub(r', !\w+ !\d+.*$','',d[2]);line_numbers[d[1]]=number;blocks[d[1]]=block
 for t in tensors:
  arg=re.search(r'[^,()]*ptr addrspace\(\d+\)[^,]*%'+re.escape(t)+r'\.coerce(?=[,)])',m.group())
  if not arg or 'noalias'not in arg.group():raise ValueError('LLVM distinct parameter missing '+t)
  if t=='x'and 'readonly'not in arg.group():raise ValueError('LLVM input not readonly')
 fn=next(f for f in ir.native_functions if f.symbol=='main_kernel');proof=prove_loop_domains(fn);ind={}
 for loop in proof.loops:
  if type(loop.iterations_per_entry)is int and loop.status.startswith('proved') and loop.induction:
   ind['%'+loop.induction]=(loop.initial,loop.step,loop.iterations_per_entry,loop.blocks)
 def atom(s):
  s=s.strip()
  if re.fullmatch(r'-?\d+',s):return ('const',int(s))
  if s in ind:return ('iv',s)
  if s not in defs:raise ValueError('unknown native address operand '+s)
  e=defs[s]
  if '@llvm.mxc.block.id.x()'in e:return ('bx',)
  if '@llvm.mxc.thread.id.x()'in e:return ('tx',)
  q=re.fullmatch(r'(zext|sext|trunc)(?: nneg)? i\d+ (%[\w.$-]+) to i\d+',e)
  if q:return atom(q[2])
  q=re.fullmatch(r'(add|sub|mul|shl|lshr|ashr|and|or)(?: nsw| nuw| disjoint)* i\d+ ([^,]+), ([-\w.%$]+)',e)
  if q:return (q[1],atom(q[2]),atom(q[3]))
  raise ValueError('unproved native integer address: '+s+' '+e)
 def ptr(s):
  if s.endswith('.coerce')and s[1:-7]in tensors:return (s[1:-7],('const',0))
  e=defs.get(s,'');q=re.fullmatch(r'getelementptr(?: inbounds)? (.+?), ptr addrspace\(\d+\) (%[\w.$-]+), i\d+ (%[\w.$-]+|-?\d+)',e)
  if not q:raise ValueError('unproved native pointer '+s+' '+e)
  root,base=ptr(q[2]);scale=1 if q[1]=='i8'else 2 if q[1].startswith('%struct.__')else None
  if scale is None:raise ValueError('unsupported native GEP element '+q[1])
  return root,('add',base,('mul',('const',scale),atom(q[3])))
 funcs={'add':operator.add,'sub':operator.sub,'mul':operator.mul,'shl':operator.lshift,'lshr':operator.rshift,'ashr':operator.rshift,'and':operator.and_,'or':operator.or_}
 def ev(e,env):
  if e[0]=='const':return e[1]
  if e[0] in ('bx','tx'):return env[e[0]]
  if e[0]=='iv':return env[e[1]]
  return funcs[e[0]](ev(e[1],env),ev(e[2],env))
 def names(e):return {e[1]}if e[0]=='iv'else set().union(*(names(x)for x in e[1:]if isinstance(x,tuple)))
 records=[];result={}
 for number,line in enumerate(body.splitlines(),1):
  memcpy=any(x in line for x in ('@llvm.memcpy.p3.p4.i64','@llvm.memcpy.p1.p3.i64'))
  mode=('read'if '@llvm.memcpy.p3.p4.i64'in line else'write')if memcpy else 'read'if re.search(r'\bload\b',line)else'write'if re.search(r'\bstore\b',line)else None
  q=re.search(r'ptr addrspace\(([14])\)(?: noundef| align \d+| dereferenceable\(\d+\))* (%[\w.$-]+)',line)
  if mode is None or not q:continue
  root,expr=ptr(q[2]);typ=re.search(r'\b(?:load|store)\s+(<\d+ x i\d+>|i\d+|half|bfloat)',line)
  if memcpy:
   size=re.search(r', i64 (\d+), i1 false\)',line)
   if not size:raise ValueError('unproved native memcpy size')
   width=int(size[1])
  else:
   if not typ:raise ValueError('unsupported external native width '+line)
   ty=typ[1];width=2 if ty in ('half','bfloat')else math.prod(int(x)for x in re.findall(r'\d+',ty))//8
  ivs=sorted(names(expr));counter=result.setdefault((root,mode),collections.Counter());requests=0
  for coord in itertools.product(*(range(ind[v][2])for v in ivs)):
   env={'bx':0,**{v:ind[v][0]+n*ind[v][1]for v,n in zip(ivs,coord)}}
   for tx in range(1 if mode=='write'and len(tensors[root])==1 else 256):
    offset=ev(expr,{**env,'tx':tx});last=ev(expr,{**env,'tx':tx,'bx':7});stride=tensors[root][1]*2 if len(tensors[root])==2 else 2
    if last-offset!=7*stride:raise ValueError('LLVM row stride mismatch')
    counter.update(range(offset,offset+width));requests+=1
  records.append({'tensor':root,'mode':mode,'relative_kernel_line':number,'pointer_SSA':q[2],'byte_expression':repr(expr),'native_loop_inductions':ivs,'request_width_bytes':width,'requests_per_CTA':requests})
 if set(tensors)!={r['tensor']for r in records}:raise ValueError('LLVM external coverage missing')
 return result,records
def audit_cache_sources(bundle,ir,plan):
 expected_top={'schema','source_ir_sha256','rows','cols','grid','block','accesses','original_only','numeric_cost_changes','assumptions'}
 if set(plan)!=expected_top or plan['schema']!=RULE or plan['original_only']is not True or plan['numeric_cost_changes']is not False:raise ValueError('schema/hidden policy')
 digest=hashlib.sha256(json.dumps(encode(ir),sort_keys=True,separators=(',',':')).encode()).hexdigest()
 if plan['source_ir_sha256']!=digest:raise ValueError('IR identity mismatch')
 buffers={b.id:b for b in ir.buffers};nodes={n.id:n for n in ir.nodes};domains={d.id:d for d in ir.domains};stage=ir.stages[0]
 rows,cols=plan['rows'],plan['cols'];used={a.buffer for n in ir.nodes for a in ((n.destination_address if n.kind=='write'else n.address),)if a is not None and a.space=='global'};tensors={k:[e.value for e in buffers[k].shape]for k in used};roots={}
 if tensors['x']!=[rows,cols]or plan['grid']!=[rows,1,1]or plan['block']!=[256,1,1]or [v.value for v in stage.grid]!=plan['grid']or [v.value for v in stage.block]!=plan['block']:raise ValueError('launch/shape mismatch')
 for name,shape in tensors.items():
  b=buffers[name];root=b.id
  if b.alias_of is not None:
   rb=buffers[b.alias_of]
   if b.alias_of!='public_'+b.id or b.byte_offset is None or b.byte_offset.op!='const' or b.byte_offset.value!=0 or rb.alias_of is not None or rb.byte_offset is not None or math.prod(e.value for e in rb.shape)!=math.prod(e.value for e in b.shape) or [e.value for e in rb.strides]!=[math.prod(e.value for e in rb.shape[k+1:])for k in range(len(rb.shape))] or rb.storage_dtype!=b.storage_dtype:raise ValueError('root alias mismatch')
   root=rb.id
  elif b.byte_offset is not None:raise ValueError('unproved root offset')
  roots[name]=root
  if shape not in ([rows,cols],[rows])or [e.value for e in b.strides]!=([cols,1]if len(shape)==2 else[1])or b.storage_dtype not in ('fp16','bf16'):raise ValueError('unproved buffer alias/stride/storage')
 if len(set(roots.values()))!=len(roots):raise ValueError('distinct external parameters cannot share root storage')
 source={k:bundle.artifact(k).payload for k in ('tir','compile_input','llvm')}
 for artifact,payload in source.items():
  pins={r.sha256 for r in stage.sources if r.artifact_id==artifact}
  if pins!={hashlib.sha256(payload.encode()).hexdigest()}:raise ValueError('source hash does not match independently audited IR '+artifact)
 for t in tensors:
  if not re.search(r'__restrict__\s+'+re.escape(t)+r'\b',source['compile_input']):raise ValueError('MACA distinct allocation contract')
 # TIR is independently audited upstream; additionally verify all external
 # tensor names occur as actual buffer subscripts, not only declarations.
 tir=ast.parse(source['tir'])
 for t in tensors:
  if not any(isinstance(n,ast.Subscript)and isinstance(n.value,ast.Name)and n.value.id==t for n in ast.walk(tir)):raise ValueError('TIR tensor access missing')
 parents={}
 def visit(k,serial):
  if k in parents:raise ValueError('ambiguous global node ownership')
  n=nodes[k];parents[k]=serial
  more=serial+((k,)if n.kind=='for'and domains[n.domain].kind=='serial'else())
  for child in n.children:visit(child,more)
 for root in stage.roots:visit(root,())
 expected={n.id for n in ir.nodes if (n.destination_address if n.kind=='write'else n.address)is not None and (n.destination_address if n.kind=='write'else n.address).space=='global'}
 if set(plan['accesses'])!=expected:raise ValueError('global site coverage')
 counters={};intervals={};records=[]
 entry_keys={'tensor','backing_buffer','work_axes','tile_shape','valid_shape','tensor_shape','element_bytes','transaction_bytes','allocation_bytes','access_id','source_loop_trips','serial_loop_ids','byte_start_at_row0_tile0','byte_extent','physical_row_stride_bytes','address','work','sources'}
 for ident,s in plan['accesses'].items():
  n=nodes[ident];a=n.destination_address if n.kind=='write'else n.address;shape=tensors[a.buffer];loops=parents[ident];w=n.work
  if a.mask.op!='const'or a.mask.value is not True or n.condition is not None:raise ValueError('mask/condition mismatch')
  if w is None or w.unit!='bytes'or w.incorporated_domains:raise ValueError('request contract')
  if len(loops)>1:raise ValueError('nested global loop')
  trips=math.prod(domains[nodes[k].domain].extent.value for k in loops);local=[domains[d]for d in w.domains if domains[d].kind!='serial']
  counter=counters.setdefault((a.buffer,'write'if n.kind=='write'else'read'),collections.Counter());sets=[]
  for tile in range(trips):
   env={'bx':0,**{domains[nodes[k].domain].iterator:tile for k in loops}};covered=[]
   for coords in itertools.product(*(range(d.extent.value)for d in local)):
    e={**env,**dict(zip((d.iterator for d in local),coords))};off=val(a.byte_offset,e)
    covered.extend(range(off,off+w.per_invocation.value))
   if not covered or len(covered)!=len(set(covered))or max(covered)-min(covered)+1!=len(covered):raise ValueError('noncontiguous/repeated request bytes')
   if row_coefficient(a.byte_offset)!=(cols*2 if len(shape)==2 else 2):raise ValueError('IR physical row coefficient')
   counter.update(covered);sets.append((min(covered),max(covered)+1))
  lo,hi=sets[0];width=hi-lo
  if len(sets)*width!=w.actual_executions.value*w.per_invocation.value:raise ValueError('logical byte count')
  if sets!=[(lo+t*width,hi+t*width)for t in range(trips)]:raise ValueError('tile progression differs')
  full=lo==0 and width*trips==cols*2
  if len(shape)==1:
   if sets!=[(0,2)]:raise ValueError('scalar output shape')
   tensor=roots[a.buffer];axes=['bx'];tile_shape=[1];ts=shape
  else:
   if not full and trips!=1:raise ValueError('unsupported disjoint loop view')
   tensor=roots[a.buffer] if full else roots[a.buffer]+'__byte_segment_'+str(lo);axes=['bx']+[k for k in loops if domains[nodes[k].domain].extent.value>1];tile_shape=[1,width//2];ts=shape if full else[rows,width//2]
  wanted={'tensor':tensor,'backing_buffer':roots[a.buffer],'work_axes':axes,'tile_shape':tile_shape,'valid_shape':tile_shape,'tensor_shape':ts,'element_bytes':2.,'transaction_bytes':float(width),'allocation_bytes':float(width),'access_id':ident,'source_loop_trips':trips,'serial_loop_ids':list(loops),'byte_start_at_row0_tile0':lo,'byte_extent':width,'physical_row_stride_bytes':cols*2 if len(shape)==2 else 2,'address':encode(a),'work':encode(w),'sources':encode(n.sources)}
  if set(s)!=entry_keys or s!=wanted:raise ValueError('physical tile mapping mismatch '+ident)
  intervals[ident]=(roots[a.buffer],n.kind,sets);records.append({'site':ident,'backing_buffer':roots[a.buffer],'byte_ranges_row0':sets,'cache_tensor':tensor,'work_axes':axes,'request_bytes_per_execution':width,'requests_per_CTA':trips})
 if ('x','write')in counters:raise ValueError('intermediate input overwrite prohibits immutable reuse')
 maca,mrecords=parse_raw(source['compile_input'],tensors)
 if maca!=counters:raise ValueError('MACA/IR full external byte multiset mismatch')
 llvm,lrecords=llvm_bytes(source['llvm'],ir,tensors)
 if llvm!=maca:raise ValueError('LLVM/MACA full external byte multiset mismatch')
 pairs=[]
 for a,b in itertools.combinations(intervals,2):
  ta,ka,ra=intervals[a];tb,kb,rb=intervals[b]
  if ta!=tb or ka!='read'or kb!='read':continue
  aa=set(x for lo,hi in ra for x in range(lo,hi));bb=set(x for lo,hi in rb for x in range(lo,hi));overlap=len(aa&bb)
  pairs.append({'first':a,'second':b,'same_backing_buffer':True,'same_physical_byte_region':aa==bb,'overlap_bytes':overlap,'first_unique_bytes':len(aa),'second_unique_bytes':len(bb),'no_intermediate_input_writes':True,'request_order':'original Program tree/loops unchanged; raw source lexical order shown','cache_identity_equal_for_matching_tile_values':plan['accesses'][a]['tensor']==plan['accesses'][b]['tensor']})
 return {'status':'pass','schema':RULE,'source_ir_sha256':digest,'source_sha256':hashlib.sha256(source['compile_input'].encode()).hexdigest(),'source_hashes':{k:hashlib.sha256(v.encode()).hexdigest()for k,v in source.items()},'sites':records,'MACA_requests':mrecords,'LLVM_requests':lrecords,'physical_reuse_pairs':pairs,'all_rows_proof':'symbolically affine row coefficients with complete local/tile coordinate enumeration; no row wrap','no_intermediate_input_writes':True,'physical_line_set_or_hit_rate_certified':False}

def audit_cache_program(original,candidate,plan):
 from tilesight import program_to_snapshot
 from tilesight.modeling.program.contract import Load,Store,Sequence,Loop
 old={s.path:s.op for s in original.op_sites()};new={s.path:s.op for s in candidate.op_sites()};seen=set()
 if set(old)!=set(new):raise ValueError('operation paths changed')
 for path,op in new.items():
  if isinstance(op,(Load,Store))and'global'in(op.source,op.destination):
   s=plan['accesses'][op.op_id];a=op.access
   expected={k:s[k]for k in ('tensor','tile_shape','element_bytes','valid_shape','tensor_shape','transaction_bytes','allocation_bytes','access_id')};expected['index_map']={'kind':'projection','work_axes':s['work_axes']}
   if a is None or a.canonical()!=expected or old[path].bytes!=a.executed_bytes:raise ValueError('Program access or byte delta')
   if any(k not in path.split('/')for k in s['serial_loop_ids']):raise ValueError('loop coordinate out of lexical scope')
   seen.add(op.op_id)
 if seen!=set(plan['accesses']):raise ValueError('missing global sites')
 def strip(n):
  if isinstance(n,(Load,Store))and n.op_id in seen:return replace(n,bytes=next(v.bytes for v in old.values()if v.op_id==n.op_id),access=None)
  if isinstance(n,Sequence):return replace(n,children=tuple(strip(c)for c in n.children))
  if isinstance(n,Loop):return replace(n,body=strip(n.body),prologue=strip(n.prologue),epilogue=strip(n.epilogue))
  return n
 l=candidate.launches[0];metadata=dict(l.metadata)
 if metadata.pop('cache_channel',None)!=RULE:raise ValueError('opt-in channel missing')
 restored=replace(candidate,launches=(replace(l,body=strip(l.body),metadata=metadata),))
 if program_to_snapshot(restored)!=program_to_snapshot(original):raise ValueError('math/carry/loop/sync/resource or other node changed')
 return {'status':'pass','sites':sorted(seen),'whole_program_unchanged_after_removing_access_and_opt_in':True,'math_dependency_sync_launch_resource_unchanged':True}
