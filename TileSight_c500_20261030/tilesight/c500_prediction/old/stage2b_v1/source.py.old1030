"""Static AST execution graph and target-only SSA/CFG. Never executes TIR/source."""
import ast,re,math
from collections import Counter
from pathlib import Path
from .common import *

_hash_cache={}
def location(base,p,n,method='static_AST'):
 stat=p.stat();key=(str(p),stat.st_mtime_ns,stat.st_size,stat.st_ino)
 if key not in _hash_cache:_hash_cache[key]=sha(p)
 return {'file':str(p.relative_to(base)),'sha256':_hash_cache[key],'line':getattr(n,'lineno',n if isinstance(n,int) else 1),'column':getattr(n,'col_offset',0),'end_line':getattr(n,'end_lineno',None),'method':method}

def target_ir(base):
 cp=base/'evidence/compilation/compile_00/compile_input.maca';ip=base/'ir/compile_00/kernel.ll'
 code=cp.read_text();syms=re.findall(r'__launch_bounds__\([^)]*\)\s+(\w+)\(',code)
 if not syms:raise ValueError('missing compiled kernel symbol')
 lines=ip.read_text().splitlines();functions=[]
 for sym in syms:
  starts=[i for i,l in enumerate(lines) if l.startswith('define ') and '@'+sym+'(' in l]
  if len(starts)!=1:raise ValueError('ambiguous target IR '+sym)
  start=starts[0];end=next(i for i in range(start+1,len(lines)) if lines[i]=='}');nodes=[];blocks=[]
  for i in range(start+1,end):
   l=lines[i];m=re.match(r'\s*(%[\w.$-]+) = (.*)',l)
   if re.match(r'^[\w.$-]+:',l):blocks.append({'label':l.split(':')[0],**location(base,ip,i+1,'target_LLVM_block')})
   if m or re.match(r'\s*(?:store |(?:tail )?call |br |switch |ret )',l):
    ident,text=m.groups() if m else ('effect@'+str(i+1),l.strip());uses=re.findall(r'%[\w.$-]+',text.split(', !')[0]);nodes.append({'id':ident,'text':text,'uses':uses,**location(base,ip,i+1,'target_LLVM_SSA_CFG')})
  byid={n['id']:n for n in nodes};handles={u for n in nodes for u in n['uses'] if u.endswith('.coerce') and u not in byid};origins={k:set() for k in byid}
  changed=True
  while changed:
   changed=False
   for n in nodes:
    prior=len(origins[n['id']])
    for u in n['uses']:
     if u in handles:origins[n['id']].add(u)
     elif u in origins:origins[n['id']].update(origins[u])
    if len(origins[n['id']])!=prior:changed=True
  for n in nodes:n['input_handles']=sorted(origins[n['id']])
  calls=Counter(re.findall(r'@([\w.]+)\(', '\n'.join(n['text'] for n in nodes)))
  functions.append({'symbol':sym,'source':location(base,ip,start+1,'target_function_boundary'),'end_line':end+1,'blocks':blocks,'nodes':nodes,'calls':dict(calls),'has_CFG':any(n['text'].startswith(('br ','switch ','phi ')) for n in nodes),'final_ISA_proved':False})
 return {'functions':functions,'compile_input':location(base,cp,1,'frozen_compile_input'),'counts_are_lexical_sites_not_dynamic_work':True,'source_intrinsic_calls':dict(Counter(re.findall(r'\b(__\w+|(?:log|exp|sqrt|rsqrt|sin|cos|tanh|pow|fmod|floor|ceil|round|trunc|copysign|fabs)f)\(',code))),'scope':'actual __launch_bounds__ target entries only; LLVM representation, NOT final instruction fusion/cache/scheduling'}

def extract(base):
 p=base/'evidence/compilation/jit_00/tir.py';tree=ast.parse(p.read_text());parents={c:n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)};buf={};loops=[];nodes=[];writes=set();reads=set()
 for n in ast.walk(tree):
  if isinstance(n,(ast.Assign,ast.AnnAssign)):
   t=n.targets[0] if isinstance(n,ast.Assign) else n.target;v=n.value
   if isinstance(v,ast.Call) and fn(v.func) in ('match_buffer','sblock_alloc_buffer','alloc_buffer','Buffer'):
    kind=fn(v.func);a=v.args;match=kind=='match_buffer';shape=literal(a[1 if match else 0]);dtype=literal(a[2 if match else 1]) if len(a)>(2 if match else 1) else next((literal(k.value) for k in v.keywords if k.arg=='dtype'),None)
    buf[expr(t)]={'shape':shape,'dtype':dtype or 'float32','kind':kind,'definition':expr(v),'scope':next((literal(k.value) for k in v.keywords if k.arg=='scope'),'global' if match else 'view' if kind=='Buffer' else 'unknown'),**location(base,p,n)}
  if isinstance(n,ast.For):
   it=n.iter;kind=fn(it.func) if isinstance(it,ast.Call) else type(it).__name__;domain=[expr(x) for x in it.args] if isinstance(it,ast.Call) else [expr(it)];ext=literal(it.args[0]) if isinstance(it,ast.Call) and len(it.args)==1 else None
   if isinstance(it,ast.Call) and kind in ('serial','range') and len(it.args)==2 and all(isinstance(literal(x),int) for x in it.args):ext=literal(it.args[1])-literal(it.args[0])
   loops.append({'id':'loop@'+str(n.lineno),'variable':expr(n.target),'kind':kind,'domain':domain,'extent_if_constant':ext,'binding':next((literal(k.value) for k in it.keywords if k.arg=='thread'),None) if isinstance(it,ast.Call) else None,'annotations':[{k.arg:expr(k.value)} for k in it.keywords] if isinstance(it,ast.Call) else [],**location(base,p,n)})
  if isinstance(n,(ast.Assign,ast.AnnAssign,ast.AugAssign,ast.If,ast.For,ast.While,ast.Call)):
   if isinstance(n,ast.Call) and fn(n.func) in ('match_buffer','sblock_alloc_buffer','alloc_buffer','Buffer','region','reads','writes','thread_binding','parallel','serial'):continue
   if isinstance(n,ast.Call) and not isinstance(parents.get(n),ast.Expr):continue
   t=n.targets[0] if isinstance(n,ast.Assign) else getattr(n,'target',None);v=getattr(n,'value',None)
   if isinstance(n,ast.Call):kind='activity_'+fn(n.func)
   elif isinstance(t,ast.Subscript):kind='buffer_store';writes.add(fn(t.value))
   elif isinstance(n,ast.If):kind='condition'
   elif isinstance(n,(ast.For,ast.While)):kind='loop'
   elif t is not None and expr(t) in buf:continue
   else:kind='scalar_assignment'
   ctx=[];cur=n
   while cur in parents:
    cur=parents[cur]
    if isinstance(cur,ast.For):ctx.append('loop@'+str(cur.lineno))
    elif isinstance(cur,ast.If):ctx.append({'condition':expr(cur.test),'line':cur.lineno,'branch':'conditional_context'})
   rhs=v if v is not None else n.test if isinstance(n,ast.If) else n.iter if isinstance(n,ast.For) else n.test if isinstance(n,ast.While) else n
   sites=[]
   for s in ast.walk(rhs):
    if isinstance(s,(ast.BinOp,ast.UnaryOp,ast.Compare,ast.BoolOp,ast.Call,ast.Subscript,ast.Constant)):
     cur=s;category='data'
     while cur in parents and cur is not rhs:
      par=parents[cur]
      if isinstance(par,ast.Subscript) and par.slice is cur:category='index';break
      cur=par
     if isinstance(s,ast.Subscript) and isinstance(s.ctx,ast.Load):reads.add(fn(s.value))
     sites.append({'AST':type(s).__name__,'expression':expr(s),'category':category,**location(base,p,s)})
   nodes.append({'id':'tir@'+str(n.lineno)+':'+str(n.col_offset),'kind':kind,'target':expr(t) if t is not None else None,'expression':expr(rhs) if not isinstance(rhs,(ast.For,ast.While)) else expr(rhs.iter if isinstance(rhs,ast.For) else rhs.test),'context':list(reversed(ctx)),'sites':sites,**location(base,p,n)})
 ac=read(base/'evidence/actual_configuration.json');resources=ac.get('resources',{});ir=target_ir(base)
 launch_binding={l['binding']:l['extent_if_constant'] for l in loops if l['kind']=='thread_binding'};launch_checks=[]
 for axis,field in [('blockIdx.x','grid_x'),('blockIdx.y','grid_y'),('blockIdx.z','grid_z'),('threadIdx.x','block_x'),('threadIdx.y','block_y'),('threadIdx.z','block_z')]:
  launch_checks.append({'TIR_binding':axis,'TIR_extent':launch_binding.get(axis,1),'resource_field':field,'recorded':resources.get(field,1),'matches':launch_binding.get(axis,1)==resources.get(field,1)})
 bindings=[]
 for name,b in buf.items():
  if b['kind']=='match_buffer':bindings.append({'TIR_buffer':name,'TIR_handle':b['definition'].split('(',1)[1].split(',')[0],'storage':b,'public_binding_status':'trace_frozen_wrapper_host_before_certification'})
 excerpts=[]; selected_classes={str(x.get('class','')).split('.')[-1] for x in ac.get('kernels',[])}; selected_classes.add(read(base/'evidence/invocation.json').get('op','').split('.')[-1])
 sources=[(f,f.read_text()) for f in sorted((base/'evidence/source').rglob('*.py'))]
 parsed=[(f,src,ast.parse(src)) for f,src in sources]
 changed=True
 while changed:
  changed=False
  for f,src,a in parsed:
   for c in ast.walk(a):
    if isinstance(c,ast.ClassDef) and c.name in selected_classes:
     for parent in c.bases:
      if fn(parent) not in selected_classes:selected_classes.add(fn(parent));changed=True
 for f,src,a in parsed:
  sourceparents={c:n for n in ast.walk(a) for c in ast.iter_child_nodes(n)}
  for n in ast.walk(a):
   if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in ('forward','__call__','_forward','_eager_forward','_get_kernel','_dispatch','_build_kernel','_compute','_apply'):
    cur=n;class_name=None
    while cur in sourceparents:
     cur=sourceparents[cur]
     if isinstance(cur,ast.ClassDef):class_name=cur.name;break
    if class_name not in selected_classes:continue
    lines=src.splitlines();excerpts.append({'class':class_name,'function':n.name,'text':'\n'.join(lines[n.lineno-1:n.end_lineno]),**location(base,f,n,'frozen_wrapper_AST')})
 host=base/'evidence/compilation/jit_00/generated_host.cpp';hostlines=host.read_text().splitlines()
 hostbind=[{'line':i+1,'text':l,**{k:v for k,v in location(base,host,i+1,'host_ABI_static').items() if k!='line'}} for i,l in enumerate(hostlines) if re.search(r'(DLTensor|data|strides|shape|arg_value|LaunchKernel|void\* args|kernel|cuLaunch)',l)]
 collective=[n for n in nodes if n['kind'] in ('activity_reduce','activity_cumsum','activity_cumprod','activity_gemm','activity_fill','activity_copy')]
 comm=[n for f in ir['functions'] for n in f['nodes'] if re.search(r'(barrier|shfl|shuffle|s_wait|fence|sync|lds|ds\.)',n['text'])]
 groups=[]
 for n in nodes:
  if n['kind']=='buffer_store':
   context=[l for l in loops if l['id'] in n['context']];logical=[l for l in context if l['kind']!='thread_binding'];counts=[l['extent_if_constant'] for l in logical]
   groups.append({'store_id':n['id'],'source_expression_sites_by_category':dict(Counter(s['category'] for s in n['sites'])),'logical_iterations_per_CTA':math.prod(counts) if all(isinstance(x,int) for x in counts) else None,'domain':logical,'conditional_context':[x for x in n['context'] if isinstance(x,dict)],'policy':'source-expression-v1; parallel domains counted once, thread_binding is physical mapping, never an extra multiplier; padding/conditions separate; not LLVM or ISA instruction counts'})
 source_edges=[];definitions={}
 for node in sorted(nodes,key=lambda x:(x['line'],x['column'])):
  try:sub=ast.parse(node['expression'],mode='eval').body
  except SyntaxError:sub=None
  used=sorted({x.id for x in ast.walk(sub) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load)}) if sub is not None else []
  node['read_symbols']=used;node['definition_dependencies']=[definitions[x] for x in used if x in definitions];node['loop_carried_candidates']=[x for x in used if x in definitions and definitions[x]['target'] and (definitions[x]['target']==node['target'] or definitions[x]['target'].split('[')[0]==str(node['target']).split('[')[0])]
  for dep in node['definition_dependencies']:source_edges.append({'from':dep['id'],'to':node['id'],'symbol':dep['target'],'scope':'lexical dependency; loops/branches retained in contexts, not dynamic SSA unrolling'})
  if node['target']:definitions[node['target'].split('[')[0]]={'id':node['id'],'target':node['target'],'line':node['line']}
 return {'schema':'stage2b.execution_graph.v1','source_dependency_edges':source_edges,'launch_crosscheck':launch_checks,'buffers':buf,'loops':loops,'nodes':nodes,'resources':resources,'actual_kernels':ac.get('kernels',[]),'planned_configuration_used_for_model':False,'IR':ir,'collective_activities':collective,'communication_IR':comm,'dynamic_source_domains':groups,'bindings':{'public_inputs':read(base/'evidence/inputs.json'),'invocation':read(base/'evidence/invocation.json'),'TIR_buffers':bindings,'wrapper_functions':excerpts,'host_ABI':hostbind,'complete_binding_certified':False},'source_reads':sorted(reads),'source_writes':sorted(writes),'scope':'source graph accepts multi-store, CFG, loops, aliases and collectives without claiming an implemented Program adapter or exact normalized costs'}
