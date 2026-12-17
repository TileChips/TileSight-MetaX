import ast, math, re, json, hashlib
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def dot(n):
 if isinstance(n,ast.Name):return n.id
 if isinstance(n,ast.Attribute):return dot(n.value)+'.'+n.attr
 return ''
def fact(base,p,n,value,method='ast_static'):
 return {'value':value,'source':str(p.relative_to(base)),'location':{'line':n if isinstance(n,int) else n.lineno,'end_line':n if isinstance(n,int) else getattr(n,'end_lineno',n.lineno)},'sha256':sha(p),'method':method,'kind':'static_parse'}
def evidence_lines(base,p,pattern):return [fact(base,p,i,s.strip(),'lexical_crosscheck') for i,s in enumerate(p.read_text().splitlines(),1) if re.search(pattern,s)]

def overlay(base):
 ev=base/'evidence';p=ev/'compilation/jit_00/tir.py';tree=ast.parse(p.read_text());nodes=[];buffers={};parents={c:n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
 def context(n):
  ctx=[]
  while n in parents:
   n=parents[n]
   if isinstance(n,ast.For):ctx.append({'loop_variable':ast.unparse(n.target),'iterator':ast.unparse(n.iter),'line':n.lineno})
   elif isinstance(n,ast.If):ctx.append({'condition':ast.unparse(n.test),'line':n.lineno})
  return list(reversed(ctx))
 for n in ast.walk(tree):
  if isinstance(n,(ast.Assign,ast.AnnAssign)):
   target=n.targets[0] if isinstance(n,ast.Assign) else n.target;v=n.value
   if isinstance(v,ast.Call) and dot(v.func) in ['T.match_buffer','T.sblock_alloc_buffer','T.alloc_buffer']:
    match=dot(v.func)=='T.match_buffer';shape=ast.literal_eval(v.args[1 if match else 0]);dtype=ast.literal_eval(v.args[2 if match else 1]);name=ast.unparse(target)
    buffers[name]={'shape':list(shape),'dtype':dtype,'handle':ast.unparse(v.args[0]) if match else None,'scope':{k.arg:ast.unparse(k.value) for k in v.keywords}};nodes.append({**fact(base,p,n,buffers[name]),'category':'buffer'})
   else:
    loads=[{'buffer':ast.unparse(x.value),'index':ast.unparse(x.slice)} for x in ast.walk(v) if isinstance(x,ast.Subscript)]
    category='data_arithmetic' if isinstance(target,ast.Subscript) else 'scalar_or_index_assignment'
    nodes.append({**fact(base,p,n,{'target':ast.unparse(target),'rhs':ast.unparse(v),'loads':loads,'dependencies':sorted({x.id for x in ast.walk(v) if isinstance(x,ast.Name)}),'context':context(n),'casts':[ast.unparse(x) for x in ast.walk(v) if isinstance(x,ast.Call) and dot(x.func) in ['T.Cast','T.cast']],'calls':[dot(x.func) for x in ast.walk(v) if isinstance(x,ast.Call)]}), 'category':category})
  elif isinstance(n,ast.Call) and dot(n.func) in ['T.copy','T.region']:
   nodes.append({**fact(base,p,n,{'expression':ast.unparse(n),'context':context(n)}),'category':'memory_transfer'})
  elif isinstance(n,ast.If):nodes.append({**fact(base,p,n,{'condition':ast.unparse(n.test),'context':context(n)}),'category':'control_mask'})
 stores=[n for n in nodes if n['category']=='data_arithmetic'];assert len(stores)==1,'Expected one data store expression'
 a=read(ev/'actual_configuration.json');inputs=read(ev/'inputs.json');inv=read(ev/'invocation.json');host=ev/'compilation/jit_00/generated_host.cpp';ht=host.read_text();code=ev/'compilation/compile_00/compile_input.maca';ct=code.read_text();ir=base/'ir/compile_00/kernel.ll';it=ir.read_text()
 public=[t['name'] for t in inputs['tensors']];matches=[(k,v) for k,v in buffers.items() if v['handle']];order=[name for _,name in sorted((int(i),name) for i,name in re.findall(r'\[(\d+)\]\.v_ptr\) = (\w+);',ht))]
 assert order==[k for k,v in matches],('host pointer order',order,matches)
 bindings=[]
 for i,(name,buf) in enumerate(matches):
  isout=i==len(matches)-1
  tensor=None if isout else inputs['tensors'][i]
  if tensor:
   assert tensor['name'] in inv['forward_arguments'];assert math.prod(tensor['actual_shape'])==math.prod(buf['shape']);assert tensor['dtype']==buf['dtype']
   assert tuple(tensor['stride'])==tuple(math.prod(tensor['actual_shape'][j+1:]) for j in range(len(tensor['actual_shape'])))
   assert 'tensor' in inv['forward_arguments'][tensor['name']]
  assert name+' dtype mismatch, expected '+buf['dtype'] in ht, 'host dtype check'
  assert re.search(r'\w*'+name+r'_shape\)\[0\]\) == '+str(buf['shape'][0])+r'\)',ht),'host shape check'
  bindings.append({'public_input':tensor['name'] if tensor else 'output','public_shape':tensor['actual_shape'] if tensor else inputs['tensors'][0]['actual_shape'],'host_argument_index':i,'host_pointer':name,'tir_handle':buf['handle'],'tir_buffer':name,'kernel_shape':buf['shape'],'dtype':buf['dtype'],'alias':'contiguous flatten preserves elements/physical identity; output reshape restores public shape','sources':evidence_lines(base,host,r'args\)\['+str(i)+r'\]|\['+str(i)+r'\]\.v_ptr|'+name+r'_shape')+[fact(base,ev/'inputs.json',1,tensor or 'output shape inferred from frozen wrapper and input shape','json_metadata')]+[fact(base,ev/'invocation.json',1,inv['forward_arguments'],'json_metadata')]})
 wrapper=ev/'source/src/tileops/kernels/elementwise/_base.py';flat=ev/'source/src/tileops/kernels/elementwise/_broadcast.py'
 assert '_flat(' in wrapper.read_text() and '.reshape(' in wrapper.read_text();assert 'def _flat(' in flat.read_text()
 runtime=a['kernels'][0]['config'];threads=runtime['threads'];npt=runtime['num_per_thread'];tile=threads*npt;N=math.prod(matches[-1][1]['shape']);dtype=matches[-1][1]['dtype']
 launch=[n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and dot(n.iter.func)=='T.thread_binding']
 launchvals={ast.literal_eval(k.value):ast.literal_eval(n.iter.args[0]) for n in launch for k in n.iter.keywords if k.arg=='thread'}
 assert launchvals['threadIdx.x']==threads and launchvals['blockIdx.x']==a['resources']['grid_x'];assert N==tile*launchvals['blockIdx.x'];assert '__launch_bounds__('+str(threads) in ct
 par=[ast.literal_eval(n.iter.args[0]) for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and dot(n.iter.func)=='T.parallel'];assert par==[threads,npt]
 expr=stores[0]['value']['rhs'];kind='add' if isinstance(next(n for n in ast.walk(tree) if isinstance(n,(ast.Assign,ast.AnnAssign)) and isinstance(n.targets[0] if isinstance(n,ast.Assign) else n.target,ast.Subscript)).value,ast.BinOp) else 'relu' if 'T.if_then_else' in expr else 'sqrt' if 'T.sqrt' in expr else 'exp' if 'T.exp' in expr else 'log' if 'T.__log' in expr else None
 assert kind, 'Unknown data math'
 assert all(launchvals.get('threadIdx.'+axis,1)==a['resources']['block_'+axis] for axis in ['x','y','z'])
 assert a['resources']['grid_y']==a['resources']['grid_z']==1
 assert not re.search(r'\b(?:__shared__|__syncthreads|__shfl|AllReduce)\b',ct), 'communication requires new adapter'
 if not (kind=='add' and math.prod(matches[1][1]['shape'])!=N):
  for node in ast.walk(tree):
   if isinstance(node,ast.Call) and dot(node.func)=='T.region' and isinstance(node.args[0],ast.Subscript) and ast.unparse(node.args[0].value) in dict(matches):
    assert ast.unparse(node.args[0].slice)=='bx * '+str(tile), 'global TIR offset mismatch'
    assert ast.literal_eval(node.args[2])==tile, 'global TIR region size mismatch'
  assert all(tuple(v['shape'])==(tile,) for v in buffers.values() if not v['handle']), 'local buffer tile mismatch'
 if kind=='add':assert inv['constructor'].get('alpha')==1, 'non-unit alpha not admitted'
 if kind=='relu':assert inv['constructor'].get('inplace') is False, 'inplace alias not admitted'
 bcast=kind=='add' and math.prod(matches[1][1]['shape'])!=N
 if kind=='log':assert '__logf(' in ct and 'llvm.log.f32' in it
 if kind in ['sqrt','exp','log']:
  assert 'T.Cast(\'float32\'' in expr or 'T.Cast("float32"' in expr
  assert ('llvm.convert.from.fp16' in it or 'llvm.mxc.cvt.f32.f16' in it or 'llvm.mxc.cvt.f32.f16' in it or '__half22float2' in ct) if dtype=='float16' else ('bitcast i32' in it and 'to float' in it)
  assert ('fptrunc' in it or 'convert.to.fp16' in it) if dtype=='float16' else ('32767' in it or 'f32tobf16' in it)
 if kind=='add':assert ('fadd' in it and ('float' in it if dtype=='bfloat16' else '<2 x half>' in it))
 if kind=='relu':assert 'fcmp' in it and 'select i1' in it
 return {'schema':'stage2a.semantic.v1','nodes':nodes,'bindings':bindings,'public_wrapper_evidence':evidence_lines(base,ev/'source/src/tileops/ops/elementwise/_base.py',r'def _eager_forward|result = kernel|\.contiguous\('),'worker_alias_evidence':evidence_lines(base,ev/'worker_snapshot.py',r'aliases=|if k in dev|elif aliases') if (ev/'worker_snapshot.py').exists() else [],'global_access_proof':'Nonbroadcast global region indices/extent parsed and checked against bx*tile / tile; native 3D block and host dtype also crosschecked','wrapper_evidence':evidence_lines(base,wrapper,r'_flat\(|\.reshape\(')+evidence_lines(base,flat,r'def _flat|reshape|view'), 'compiler_math_evidence':evidence_lines(base,code,r'__logf|sqrtf|expf|y_reg|condval|bfloat|float2|half2'), 'IR_precision_evidence':evidence_lines(base,ir,r'fadd|fcmp|select i1|convert\.(?:from|to)\.fp16|fptrunc|to float|32767|f32tobf16|llvm\.(?:sqrt|exp|log)'), 'case':base.name,'kind':kind,'dtype':dtype,'N':N,'threads':threads,'num_per_thread':npt,'tile':tile,'grid':launchvals['blockIdx.x'],'strategy':runtime['strategy'],'broadcast':bcast,'data_store':stores[0],'scalar_parameters':fact(base,ev/'invocation.json',1,inv['constructor'],'json_metadata'), 'dynamic_count_basis':'CTA tile=parallel(threads)*parallel(npt); thread_binding represents same workers, not another factor; grid*tile=N; source/IR site counts are NOT dynamic work','tail':{'remainder':N%tile,'masked_tail':False,'proof':'N == grid*threads*npt and contiguous exact tile coverage'},'communication':'No shared/shuffle/barrier in these lowered kernel bodies (header includes not interpreted as executed work)','index_arithmetic':'preserved in AST assignments/context; not counted as data FLOPs; generic address-generation cost remains approximation','proof_limits':['IR is not final ISA','historical headers not hash-proven','SFU bit-level numeric behavior not reproduced by CPU mathematical reference']}
