"""Adapters use public KernelBuilder only. No costs/times are evaluated."""
from pathlib import Path
import ast, operator, math, dataclasses, re
import numpy as np
from tilesight import KernelBuilder, program_to_snapshot, program_from_snapshot, Options, Context
from tilesight.modeling.ops.schema import ElementwiseOpSpec, TensorOperandSpec, TensorResultSpec, ScalarWorkSpec
from tilesight.modeling.ops.throughput import resolve_throughput, ThroughputRequest
from .semantics import overlay, read, sha

def plan(s):
 t=s['tile'];d='fp16' if s['dtype']=='float16' else 'bf16';k=s['kind'];steps=[]
 def add(name,ins,out,storage,cls,compute,count=t,engine='cuda',flops=0):steps.append(dict(name=name,inputs=ins,output=out,storage=storage,op_class=cls,compute=compute,count=count,engine=engine,semantic_flops_per_op=flops))
 if k=='add':
  if d=='bf16':
   add('promote_a',['a'],'af','fp32','convert','fp32');add('promote_b',['b'],'bf','fp32','convert','fp32');add('math_add',['af','bf'],'sum','fp32','add','fp32',flops=1);add('round_output',['sum'],'out',d,'convert','fp32')
  else:add('math_add',['a','b'],'out',d,'add',d,flops=1)
 elif k=='relu':
  source='x'
  if d=='bf16':
   add('promote_x',['x'],'xf','fp32','convert','fp32');source='xf'
   add('zero_bf16_per_thread',[],'zero_bf','bf16','convert','fp32',s['threads'])
   add('zero_promote_per_thread',['zero_bf'],'zero_fp','fp32','convert','fp32',s['threads'])
  add('ordered_gt_zero',[source]+(['zero_fp'] if d=='bf16' else []),'predicate','bool','compare','fp32' if d=='bf16' else d)
  add('select_original_bits',['x','predicate']+(['zero_bf'] if d=='bf16' else []),'out',d,'select','int32')
 else:
  add('promote_x',['x'],'xf','fp32','convert','fp32');add('math_'+k,['xf'],'yf','fp32',k,'fp32',engine='sfu');add('round_output',['yf'],'out',d,'convert','fp32')
 return steps

def construct(s):
 if s['broadcast']:raise ValueError('blocked_address: exact physical B map unresolved')
 kb=KernelBuilder('native_kernel',grid={'bx':s['grid']},threads=s['threads'],residency='auto',metadata={'case':s['case'],'actual_strategy':s['strategy'],'num_per_thread':s['num_per_thread'],'native_thread_map':'offset=bx*tile+tx*num_per_thread+j','formal_prediction_allowed':False})
 d='fp16' if s['dtype']=='float16' else 'bf16';t=s['tile'];buffers={};ops=[]
 for name in ['a','b'] if s['kind']=='add' else ['x']:
  ten=kb.tensor(name,(s['N'],),d);reg=kb.fragment(name+'_reg',(t,),d);buffers[name]=reg;ops.append(kb.copy(ten['bx'],reg,name='load_'+name))
 for step in plan(s):
  out=kb.fragment(step['output'],(t,),step['storage']);ins=[buffers[n] for n in step['inputs']]
  work=ScalarWorkSpec(step['op_class'],step['count'],step['engine'],step['compute'],step['semantic_flops_per_op'],1.0,attrs={'issue_unit':'sfu_op' if step['engine']=='sfu' else 'cuda_instruction','native_role':step['name']})
  spec=ElementwiseOpSpec(step['name'],tuple(TensorOperandSpec(b.name,b.shape,b.dtype) for b in ins) or (TensorOperandSpec(out.name,out.shape,out.dtype),),TensorResultSpec(out.name,out.shape,out.dtype),(work,),compute_dtype=step['compute'],attrs={'constant':0 if not ins else None,'semantic':'ordered x>0 then original bits else positive zero' if s['kind']=='relu' else s['kind']})
  ops.append(kb.compute(step['name'],spec,reads=ins,writes=[out]));buffers[step['output']]=out
 y=kb.tensor('y',(s['N'],),d);ops.append(kb.copy(buffers['out'],y['bx'],name='store_y'));p=kb.program(name=s['case']+'_candidate')
 return p,ops

def flat_ops(snapshot):
 # Schema tree traversal counts actual operations, not duplicate references in metadata.
 found=[]
 def walk(x):
  if isinstance(x,dict):
   if x.get('type') in ['Load','Store','Compute','Sync'] and 'op_id' in x:found.append(x);return
   for v in x.values():walk(v)
  elif isinstance(x,list):
   for v in x:walk(v)
 walk(snapshot);return found

def audit(snapshot,s):
 p=program_from_snapshot(snapshot);assert program_to_snapshot(p)==snapshot,'snapshot roundtrip'
 launch=p.launches[0];assert launch.threads==s['threads'];assert len(p.launches)==1
 assert launch.work_units.count==s['grid'] if hasattr(launch.work_units,'count') else True
 expected,ops=construct(s);es=program_to_snapshot(expected)
 actual=flat_ops(snapshot);wanted=flat_ops(es);assert len(actual)==len(wanted),'missing/extra math/load/store'
 for a,b in zip(actual,wanted):
  assert a==b,'node semantics/count/dtype/access/dependency mismatch: '+str(a.get('op_id'))
 # Launch/grid/tile/loops also checked, not merely the node list.
 assert snapshot==es,'launch/grid/tile/metadata mismatch'
 return {'semantic_structure':'PASS','source_semantics':'AST expression/cast/IR checked separately','snapshot_roundtrip':'PASS','scalar_work_per_CTA':[{**x,'whole_launch_count':x['count']*s['grid'],'issue_unit':'sfu_op' if x['engine']=='sfu' else 'cuda_instruction'} for x in plan(s)],'load_bytes_per_CTA':s['tile']*2*(2 if s['kind']=='add' else 1),'store_bytes_per_CTA':s['tile']*2,'grid_threads_tile':'PASS','thread_binding_multiplier_applied':False}

def address_audit(s):
 t=s['tile'];n=s['N'];g=s['grid'];th=s['threads'];q=s['num_per_thread']
 assert th*q==t and g*t==n
 off=np.arange(th)[:,None]*q+np.arange(q)[None,:];assert np.array_equal(off.ravel(),np.arange(t))
 if not s['broadcast']:
  return {'status':'exact_contiguous_tile_partition','mapping':'native i=bx*tile+tx*npt+j; Program Projection(bx), tile contiguous','proof':'offsets [0,tile) bijective; translated CTA intervals disjoint and union [0,N); N=grid*tile, no tail','tested_offsets':t,'last_address':(g-1)*t+t-1,'physical_identity':'input/output tensors retain original flattened storage; no virtual expansion','CTA_thread_mapping_preserved':True}
 # Full actual domain, chunked; physical B identity is channel, reused across batches.
 counts={};same=0;cross=0
 for start in range(0,g,256):
  bx=np.arange(start,min(start+256,g))[:,None,None];i=np.arange(th)[None,:,None];j=np.arange(q)[None,None,:]
  v=bx*th+i;by=v//784;col=(v%784)*4+j
  a_base=by*3136//802816*802816+(by*3136%802816)//3136*3136+by*3136%802816%3136
  y=by*3136+col;physical=(by*3136%802816)//3136
  assert np.array_equal(y,bx*t+off[None,:,:]);assert np.array_equal(a_base+col,y)
  assert np.all(physical==(y//3136)%256)
  for z in physical[:,:,0]:
   unique=tuple(int(x) for x in np.unique(z));counts[len(unique)]=counts.get(len(unique),0)+1
 return {'status':'native_address_verified_Program_blocked','actual_grid':g,'actual_threads':th,'npt':q,'N':n,'all_native_element_addresses_checked':n,'physical_B_formula':'B[((bx*128+tx)//784)%256] = B[(output_index//3136)%256]','CTA_unique_B_distribution':counts,'per_thread_B_load':'one scalar B reused for 4 outputs (source + embedded IR)','cross_CTA_identity':'same channel index = same physical B address; batch repeats every 1568 CTAs','no_average_traffic_used':True,'remaining_condition':'Program must express piecewise/channel identity and overlapping footprints without changing actual grid/CTA or virtual B'}

def broadcast_probes(s):
 trials=[]
 def attempt(name,fn):
  try:obj=fn();trials.append({'name':name,'outcome':'accepted_bounded_probe','detail':str(type(obj))})
  except Exception as e:trials.append({'name':name,'outcome':'rejected','error':str(e)})
 def direct():
  k=KernelBuilder('probe',grid={'bx':s['grid']},threads=s['threads']);B=k.tensor('B',(256,),'fp16');b=k.fragment('b',(1,),'fp16');return k.copy(B['bx'],b)
 def formula():
  k=KernelBuilder('probe',grid={'bx':s['grid']},threads=s['threads']);B=k.tensor('B',(256,),'fp16');b=k.fragment('b',(1,),'fp16');return k.copy(B['(bx*128+tx)//784%256'],b)
 def positive():
  k=KernelBuilder('positive_only',grid={'n':2,'c':3},threads=128);B=k.tensor('B',(3,),'fp16');b=k.fragment('b',(1,),'fp16');k.copy(B['c'],b);return k.program()
 attempt('actual_grid_scalar_Projection',direct);attempt('formula_as_axis_is_not_affine_map',formula);attempt('positive_whole_scalar_reuse_other_grid_ONLY',positive)
 return {'trials':trials,'verdict':'blocked_address','scope':'These bounded probes do not prove all official decompositions impossible; positive probe is not a case Program and changes grid only for API demonstration. No TrafficAssumption/virtual B/mean bytes/omitted B accepted.'}

def configuration(ops,root):
 from tilesight.arch.c500 import C500
 arch=C500().set_to_microbench(root/'profiles/c500_microbenchmark_gemm_2026-08-16.json')
 options=Options(kernel_launch_s=0,host_dispatch_s=0);context=Context.from_arch_utilization(arch)
 bindings=[]
 for op in ops:
  if hasattr(op,'spec'):
   for w in op.spec.work_items:
    r=resolve_throughput(arch,ThroughputRequest(w.engine,w.dtype,w.op_class),options.throughput_fallback)
    bindings.append({'node':op.op_id,'op_class':w.op_class,'work_dtype':w.dtype.name,'scalar_count_per_CTA':w.count,'unit':dict(w.attrs)['issue_unit'],'supported_lookup':r.supported,'capacity_per_s':r.capacity_per_s,'capacity_unit':r.unit,'source':r.source,'fallback':r.fallback,'generic_oracle_capacity_divisor':2 if w.engine.name=='cuda' else 1,'no_service_time_calculated':True})
 return {'Options':options.canonical(),'Context':context.canonical(),'profile':{'class':'tilesight.arch.c500.C500','architecture_sha256':sha(root/'tilesight/arch/c500.py'),'data':'profiles/c500_microbenchmark_gemm_2026-08-16.json','sha256':sha(root/'profiles/c500_microbenchmark_gemm_2026-08-16.json')},'throughput_lookup_only':bindings,'auto_residency':'official fallback 1 CTA/SM, NOT measured occupancy; no override','approximations':['dtype-agnostic generic SFU does not establish implementation-specific cost','BF16 alias configured; explicit FP32/int32 lowering may avoid alias lookups','scalar convert models normalized conversion, not physical bit-manip instruction count','thread layout and integer index generation not independently priced','global TileAccess logical payload/cache abstraction not verified hardware transactions'],'explicit_capacities':[],'formal_prediction_allowed':False}
