"""Separate bounded source numerical references for scans and actual pool windows."""
import ast,itertools,math
import numpy as np
from .cpu_tir import Machine,Buffer,Unsupported,Limit
from .review import quant
from .common import *

def probe(base,g,operator):
 if operator not in ('074_cumsum','075_cumprod') and not (operator[:3].isdigit() and 143<=int(operator[:3])<=150):return {'status':'NOT_RUN_no_separate_reference_adapter','scope':'source interpretation and Program execution remain distinct'}
 m=Machine(limit=250000,serial_prefix=2 if operator.startswith(('074_','075_')) else None);tree=ast.parse((base/'evidence/compilation/jit_00/tir.py').read_text());func=next(n for n in tree.body if isinstance(n,ast.FunctionDef))
 try:
  with np.errstate(all='ignore'):m.body(func.body)
 except (Unsupported,Limit) as e:return {'status':'UNVERIFIED_source_reference_interpreter_limit','reason':str(e),'actions':m.steps}
 globals_={k:v for k,v in m.env.items() if isinstance(v,Buffer) and v.global_};x=globals_.get('x');output=next((v for k,v in globals_.items() if k in m.outputs and k not in ('indices','index')),None)
 if x is None or output is None:return {'status':'UNVERIFIED_reference_binding','reason':'noncovered public/core tensor name or shape'}
 if operator.startswith(('074_','075_')):
  row=x.shape[-1];values=np.asarray([x.get((0,j)) for j in range(min(row,256))],dtype=np.float32);ref=(np.cumsum if operator.startswith('074') else np.cumprod)(values,dtype=np.float32);pairs=[(key,value) for key,value in output.values.items() if key[0]==0 and key[-1]<len(ref)];assert pairs
  expected=quant(ref,output.dtype)
  for key,value in pairs:np.testing.assert_equal(value,expected[key[-1]])
  return {'status':'PASS_bounded_source_vs_independent_prefix_reference','elements':len(pairs),'serial_tiles':2,'accumulation':'FP32 sequential order, cast to actual output storage','scope':'source CPU first row first two tiles; carry across tile boundary included, not Program or full kernel execution'}
 number=int(operator[:3]);nd={143:1,144:2,145:3,146:1,147:2,148:3,149:2,150:2}[number];constructor=g['bindings']['invocation']['constructor'];public=g['bindings']['public_inputs']['tensors'][0];publicshape=public['actual_shape'];spatial=publicshape[-nd:];planes=math.prod(publicshape[:-nd]);adaptive=number>=149;average=number in (146,147,148,149)
 def tup(v):return tuple(v) if isinstance(v,list) else (v,)*nd
 if adaptive:outspatial=tup(constructor['output_size'])
 else:
  ks=tup(constructor['kernel_size']);stride=tup(constructor.get('stride',constructor['kernel_size']));padding=tup(constructor.get('padding',0));dilation=tup(constructor.get('dilation',1));ceil_mode=constructor.get('ceil_mode',False);sizes=[]
  for size,pad,dil,kernel,step in zip(spatial,padding,dilation,ks,stride):
   z=(size+2*pad-dil*(kernel-1)-1+(step-1 if ceil_mode else 0))//step+1
   if ceil_mode and (z-1)*step>=size+pad:z-=1
   sizes.append(z)
  outspatial=tuple(sizes)
 def unravel(index,shape):
  out=[]
  for d in reversed(shape):out.append(index%d);index//=d
  return tuple(reversed(out))
 def flat(index,shape):
  v=0
  for i,d in zip(index,shape):v=v*d+i
  return v
 def input_value(plane,coords):
  ix=(plane,)+tuple(coords);logical=(planes,)+tuple(spatial);offset=flat(ix,logical);key=unravel(offset,x.shape);return float(x.get(key))
 checked=0;maxerr=0.
 items=list(output.values.items());selected=items if len(items)<=32 else items[:16]+items[-16:]
 for key,got in selected:
  offset=flat(key,output.shape);coord=unravel(offset,(planes,)+tuple(outspatial));plane,o=coord[0],coord[1:]
  if adaptive:
   starts=[a*s//d for a,s,d in zip(o,spatial,outspatial)];ends=[((a+1)*s+d-1)//d for a,s,d in zip(o,spatial,outspatial)];windows=[range(a,b) for a,b in zip(starts,ends)];denom=math.prod(b-a for a,b in zip(starts,ends))
  else:
   windows=[[a*st-p+j*d for j in range(k)] for a,st,p,d,k in zip(o,stride,padding,dilation,ks)];denom=math.prod(min(a*st-p+k,size+p)-(a*st-p) for a,st,p,k,size in zip(o,stride,padding,ks,spatial))
  vals=[];indices=[]
  for coords in itertools.product(*windows):
   if all(0<=c<s for c,s in zip(coords,spatial)):vals.append(input_value(plane,coords));indices.append(flat(coords,spatial))
  if average:
   if not adaptive and not constructor.get('count_include_pad',True):denom=len(vals)
   if constructor.get('divisor_override') is not None:denom=constructor['divisor_override']
   ref=quant(np.float32(sum(vals)/denom),output.dtype)[()]
  else:ref=quant(max(vals),output.dtype)[()]
  # Device reduction order and intrinsic NaN behavior are not certified by this finite check.
  err=abs(float(got)-float(ref));maxerr=max(maxerr,err);tol=.015625*max(1,abs(float(ref))) if output.dtype=='bf16' else .001953125*max(1,abs(float(ref)))
  assert err<=tol,('source/reference pool mismatch',key,got,ref)
  if number==150:
   idx=globals_['indices'].values[key];expected=indices[int(np.argmax(vals))];assert int(idx)==expected,('pool index mismatch',key,idx,expected)
  checked+=1
 return {'status':'PASS_bounded_source_vs_independent_window_reference','outputs_checked':checked,'dimensions':nd,'padding_and_denominator':{'adaptive':adaptive,'parameters':constructor},'maximum_absolute_CPU_difference':maxerr,'scope':'first logical CTA, up to32 leading/trailing outputs, deterministic finite positive physical input values; no device bit-level, full Program or performance proof','indices_checked':number==150,'tie_NaN_boundary_coverage':'not included in this bounded finite-input test; exact source predicates/indices remain in graph'}
