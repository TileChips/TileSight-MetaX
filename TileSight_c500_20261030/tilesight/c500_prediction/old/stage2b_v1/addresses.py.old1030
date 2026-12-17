"""Native physical address samples and explicit limited Projection attempts."""
import ast,itertools,math,operator
from collections import Counter
from .common import *
from .cpu_tir import Machine,Unsupported

def probe(base,g):
 from tilesight.modeling.program.contract import TileAccess,Projection,ContractError
 p=base/'evidence/compilation/jit_00/tir.py';tree=ast.parse(p.read_text());parents={c:n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)};defs={};definitions={};physical={}
 for n in ast.walk(tree):
  if isinstance(n,(ast.Assign,ast.AnnAssign)):
   t=n.targets[0] if isinstance(n,ast.Assign) else n.target
   if isinstance(t,ast.Name):defs.setdefault(t.id,[]).append((n.lineno,n.value));definitions[t.id]=n.value
 for name,b in g['buffers'].items():
  if b['kind']=='match_buffer':physical[name]={'identity':name,'shape':b['shape'],'view':False}
  elif b['kind']=='Buffer':
   call=definitions.get(name);data=next((k.value for k in call.keywords if k.arg=='data'),None) if isinstance(call,ast.Call) else None
   if isinstance(data,ast.Attribute) and fn(data.value) in physical:physical[name]={'identity':physical[fn(data.value)]['identity'],'shape':b['shape'],'view':True,'definition':b['definition']}
 accesses=[]
 for n in ast.walk(tree):
  if not isinstance(n,ast.Subscript) or fn(n.value) not in physical:continue
  name=fn(n.value);ctx=[];conditions=[];cur=n
  while cur in parents:
   par=parents[cur]
   if isinstance(par,ast.For):ctx.append(par)
   if isinstance(par,ast.If):conditions.append((par.test,cur in par.body))
   if isinstance(par,ast.Call) and fn(par.func)=='if_then_else':
    if cur is par.args[1]:conditions.append((par.args[0],True))
    elif cur is par.args[2]:conditions.append((par.args[0],False))
   cur=par
  ctx.reverse();samples=[]
  for high in (False,True):
   m=Machine();pending=set()
   def ev(x):
    for name_ in {a.id for a in ast.walk(x) if isinstance(a,ast.Name)}:
     if name_=='T' or name_ in m.env:continue
     choices=[(line,value) for line,value in defs.get(name_,[]) if line<n.lineno and not(isinstance(value,ast.Call) and fn(value.func) in ('match_buffer','Buffer','sblock_alloc_buffer','alloc_buffer','handle'))]
     if not choices:continue
     if name_ in pending:raise Unsupported('cyclic/data-dependent address scalar '+name_)
     pending.add(name_);m.env[name_]=ev(max(choices,key=lambda z:z[0])[1]);pending.remove(name_)
    return m.ev(x)
   try:
    for loop in ctx:
     call=loop.iter;f=fn(call.func)
     if f=='grid':
      targets=loop.target.elts;extents=[int(ev(x)) for x in call.args]
      for t,e in zip(targets,extents):m.env[expr(t)]=max(0,e-1) if high else 0
     else:
      aa=[int(ev(x)) for x in call.args];start=aa[0] if len(aa)>1 else 0;end=aa[1] if len(aa)>1 else aa[0];m.env[expr(loop.target)]=max(start,end-1) if high else start
    if any(bool(ev(c))!=wanted for c,wanted in conditions):samples.append({'point':'upper' if high else 'lower','status':'inactive_guard'});continue
    index=ev(n.slice);index=index if isinstance(index,tuple) else (index,);shape=physical[name]['shape'];valid=len(index)==len(shape) and all(0<=int(i)<d for i,d in zip(index,shape));flat=0
    for i,d in zip(index,shape):flat=flat*d+int(i)
    samples.append({'point':'upper' if high else 'lower','status':'in_bounds' if valid else 'out_of_bounds_at_source_site','indices':[int(x) for x in index],'element_offset':flat,'physical_identity':physical[name]['identity'],'loop_coordinates':{expr(l.target):m.env.get(expr(l.target)) for l in ctx}})
   except (Unsupported,KeyError,TypeError,ValueError,AttributeError) as e:samples.append({'point':'upper' if high else 'lower','status':'unresolved_address_expression','reason':str(e)})
  par=parents.get(n);region=None
  if isinstance(par,ast.Call) and fn(par.func)=='region':region=[expr(x) for x in par.args[2:]]
  accesses.append({'buffer':name,'physical_tensor':physical[name],'operation':'write' if isinstance(n.ctx,ast.Store) else 'read_or_region_base','index_expression':expr(n.slice),'source':str(p.relative_to(base)),'sha256':sha(p),'line':n.lineno,'region_extents_if_copy':region,'conditions':[{'expression':expr(c),'selected_branch':b} for c,b in conditions],'samples':samples,'scope':'source scalar site/copy base corners; copy tile extents/masks retained separately; not exhaustive CTA/cache identity proof'})
 attempts=[]
 # One explicit attempt for each distinct actual physical index expression, not a generic surrogate.
 for access in accesses:
  try:TileAccess(access['physical_tensor']['identity'],{'kind':'native_expression','expression':access['index_expression']},(1,),2)
  except ContractError as e:
   # Restrict expected failure to the typed global-map constructor, not arbitrary processing errors.
   if 'must be Projection' not in str(e):raise
   attempts.append({'source_line':access['line'],'physical_tensor':access['physical_tensor']['identity'],'native_index':access['index_expression'],'interface':'TileAccess(index_map=native-expression-dict)','result':'rejected_requires_Projection','error':str(e),'proves':'this direct global expression-map form is not accepted','does_not_prove':'all Projection decompositions, explicit access partitions or mapper orders are impossible; still requires implementation-specific exact representation'})
 return {'status':'bounded_native_address_evidence','physical_aliases':physical,'accesses':accesses,'direct_map_attempts':attempts,'samples_by_status':dict(Counter(x['status'] for a in accesses for x in a['samples'])),'proof_boundary':'two correlated source-domain corner samples per site only; loops/guards/views preserved, no virtual tensor or changed CTA; incomplete address proof stays pending'}
