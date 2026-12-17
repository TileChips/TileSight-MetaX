"""Complete finite auxiliary copy/transpose proof for original multilaunch cases.

Archived source is parsed as data. NumPy evaluates our integer expression IR
in bounded coordinate chunks; no archived Python/C execution or target runtime.
"""
import re,math,hashlib
from .parsers.launch_regions import c_kernel_definitions
from .parsers.c_coordinates import guarded_lines
from .parsers.c_coordinate_ir import typed_coordinate
from .parsers.static import UnsupportedSyntax
from .llvm_value_audit import syntax_typed

def prove(data,p):
 import numpy as np
 by,t,m,h,ll,r=data;definitions={v.symbol:v for v in c_kernel_definitions(by['compile_input'].payload)};seen={};proofs=[];C=p['input_shape'][1];IS=math.prod(p['input_shape'][2:]);OC=p['weight_shape'][0];KP=math.prod(p['weight_shape'][2:]);Ktot=C*KP;OS=math.prod(p['output_shape'][2:])
 def evaluate(expr,env,cache):
  if expr in cache:return cache[expr]
  if expr.op=='const':out=expr.value
  elif expr.op=='symbol':out=env[expr.symbol]
  else:
   a=[evaluate(v,env,cache)for v in expr.args];ops={'add':lambda:a[0]+a[1],'sub':lambda:a[0]-a[1],'mul':lambda:a[0]*a[1],'floordiv':lambda:a[0]//a[1],'mod':lambda:a[0]%a[1],'shift_right':lambda:np.right_shift(a[0],a[1]),'shift_left':lambda:np.left_shift(a[0],a[1]),'bit_and':lambda:np.bitwise_and(a[0],a[1]),'bit_or':lambda:np.bitwise_or(a[0],a[1]),'bit_xor':lambda:np.bitwise_xor(a[0],a[1]),'and':lambda:np.logical_and(a[0],a[1]),'or':lambda:np.logical_or(a[0],a[1]),'not':lambda:np.logical_not(a[0]),'eq':lambda:a[0]==a[1],'ne':lambda:a[0]!=a[1],'lt':lambda:a[0]<a[1],'le':lambda:a[0]<=a[1],'gt':lambda:a[0]>a[1],'ge':lambda:a[0]>=a[1],'select':lambda:np.where(a[0],a[1],a[2]),'cast':lambda:np.asarray(a[0],dtype=np.bool_ if expr.dtype=='bool'else np.int64)}
   if expr.op not in ops:raise UnsupportedSyntax('auxiliary integer evaluator unsupported '+expr.op)
   out=ops[expr.op]()
  cache[expr]=out;return out
 for stage in p['selection'].stages:
  if stage.role=='core':continue
  definition=definitions[stage.symbol];records=guarded_lines(definition.source);bindings={v['formal']:v['backing']for v in stage.ABI['bindings']};copies=[];counter=0
  for rec in records:
   if '='not in rec.text or not rec.text.endswith(';'):continue
   match=re.fullmatch(r'(\w+)\[([^\]]+)\] = (\w+)\[([^\]]+)\];',rec.text)
   if match:copies.append((rec,match.groups()))
   elif rec.text.startswith(('for ','if ','extern ')):continue
   else:raise UnsupportedSyntax('auxiliary is not an admitted direct scalar permutation: '+rec.text)
  if not copies:raise UnsupportedSyntax('auxiliary copy inventory empty')
  for rec,(dest,dexpr,src,sexpr)in copies:
   if src not in bindings or dest not in bindings:raise UnsupportedSyntax('auxiliary copy formal/root missing')
   source,target=bindings[src],bindings[dest]
   if(source,target)==('x',p['x_materialized']):kind='NCS_to_NSC';expected=lambda i:(i//(C*IS))*IS*C+(i%IS)*C+((i//IS)%C)
   elif(source,target)==('weight',p['weight_materialized']):kind='OC_K_to_OK_C';expected=lambda i:(i//Ktot)*Ktot+(i%KP)*C+((i//KP)%C)
   elif p['rank']==3 and(source,target)==(p['output_backing'],'out'):kind='NSC_to_NCS';expected=lambda i:(i//(OS*OC))*OS*OC+(i%OC)*OS+((i//OC)%OS)
   else:raise UnsupportedSyntax('unregistered auxiliary source/target identity '+str((source,target)))
   source_size=math.prod(t['buffers'][source]['shape']);target_size=math.prod(t['buffers'][target]['shape'])
   if source_size!=target_size or t['buffers'][source]['dtype']!=t['buffers'][target]['dtype']:raise UnsupportedSyntax('auxiliary changes size or dtype')
   if target not in seen:seen[target]=np.zeros(target_size,dtype=np.bool_)
   axes=[('bx',stage.grid[0]),('by',stage.grid[1]),('bz',stage.grid[2]),('tx',math.prod(stage.block)),*rec.loops];bounds={name:(0,n-1)for name,n in axes};dst=typed_coordinate(dexpr,bounds).expression;ss=typed_coordinate(sexpr,bounds).expression;guards=tuple((typed_coordinate(expr,bounds).expression,truth)for expr,truth in rec.guards);count=math.prod(n for name,n in axes);active_count=0
   for start in range(0,count,65536):
    length=min(65536,count-start);index=np.arange(start,start+length,dtype=np.int64);env={}
    for name,n in axes[::-1]:env[name]=index%n;index=index//n
    cache={};active=np.ones(length,dtype=np.bool_)
    for pred,truth in guards:active &= np.asarray(evaluate(pred,env,cache),dtype=np.bool_) if truth else np.logical_not(evaluate(pred,env,cache))
    a=np.broadcast_to(evaluate(ss,env,cache),(length,))[active];b=np.broadcast_to(evaluate(dst,env,cache),(length,))[active]
    if np.any(a<0)or np.any(a>=source_size)or np.any(b<0)or np.any(b>=target_size):raise ValueError('actual auxiliary copy out of bound')
    if np.any(b!=expected(a)):raise ValueError('actual auxiliary permutation differs from source/public layout')
    if len(np.unique(b))!=len(b)or np.any(seen[target][b]):raise ValueError('duplicate auxiliary destination owner')
    seen[target][b]=True;active_count+=len(b)
   counter+=active_count;proofs.append({'stage':stage.symbol,'role':stage.role,'source_line':definition.line+rec.line-1,'source_root':source,'target_root':target,'kind':kind,'copy_elements':active_count,'candidate_coordinates':count,'threads':math.prod(stage.block),'all_guards_checked':True,'claim':'all finite original launch/loop/thread coordinates; exact value-preserving scalar permutation, bounds and unique destination ownership'})
  # A native data mutation cannot hide behind an address-only C proof.
  # Every actual native store must carry an unchanged loaded scalar value.
  for fn in stage.native['reachable']:
   defs={v['result']:v for v in fn['instructions']if v['result']}
   for ins in fn['instructions']:
    if ins['opcode']in {'fadd','fsub','fmul','fdiv','fpext','fptrunc'}:raise ValueError('auxiliary native changes numerical values')
    if ins['opcode']=='store':
     pieces=ins['text'].split('store ',1)[1].split(', ptr',1);typ,val=syntax_typed(pieces[0]);node=defs.get(val.removeprefix('%'))
     if not node or node['opcode']!='load' or node['representation_type']!=typ:raise ValueError('auxiliary native store is not exact same-typed loaded scalar')
  if not counter:raise ValueError('auxiliary has no active copies')
 required={p['x_materialized'],p['weight_materialized']}|({'out'}if p['rank']==3 else set())
 if set(seen)!=required or any(not bool(np.all(owners))for owners in seen.values()):raise ValueError('auxiliary materialized/public output coverage incomplete')
 return{'status':'pass','copies':proofs,'complete_targets':{root:int(v.size)for root,v in seen.items()},'numpy_version':np.__version__,'numpy_import':np.__file__,'scope':'all actual auxiliary coordinates/guards/scalar value identities, exact target coverage and no alias/size-only substitution. Not auxiliary latency or ISA execution.'}
