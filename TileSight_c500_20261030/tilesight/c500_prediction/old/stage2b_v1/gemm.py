"""Dense MACA GEMM structural adapter; synchronization remains an explicit cost gap."""
import ast,re,math
from .common import *

def parameters(base,g):
 b=g['buffers'];a,bv,c=b['a'],b['b'],b['c'];ash=next(v for k,v in b.items() if k.startswith('a_shared') and v['shape']);bsh=next(v for k,v in b.items() if k.startswith('b_shared') and v['shape']);M,K=a['shape'];N,Kb=bv['shape'];bm,bk=ash['shape'];bn,bk2=bsh['shape'];assert K==Kb and bk==bk2
 if any(x%y for x,y in [(M,bm),(N,bn),(K,bk)]):raise PendingAdapter('dense GEMM tail masks require nonuniform work audit')
 r=g['resources'];assert (r['grid_x'],r['grid_y'],r['grid_z'])==(N//bn,M//bm,1)
 code=(base/'evidence/compilation/compile_00/compile_input.maca').read_text()
 if 'rasterization' in code:raise PendingAdapter('dense kernel nonidentity CTA rasterization requires mapper proof')
 mma=re.findall(r'__builtin_mxc_mma_\w+',code);assert mma and all('16x16x16' in m for m in mma)
 return {'M':M,'N':N,'K':K,'bm':bm,'bn':bn,'bk':bk,'Ktiles':K//bk,'dtype':dt(a['dtype']),'threads':r['threads'],'grid':{'bx':r['grid_x'],'by':r['grid_y']},'barriers_per_Ktile':code.count('__syncthreads();'),'MMA_intrinsic':sorted(set(mma)),'C_storage':dt(c['dtype'])}

def construct(s):
 from tilesight import KernelBuilder
 from tilesight.modeling.ops.schema import ElementwiseOpSpec,TensorOperandSpec,TensorResultSpec,ScalarWorkSpec
 kb=KernelBuilder('actual_MACA_dense',grid=s['grid'],threads=s['threads'],residency='auto',metadata={'actual_MMA':','.join(s['MMA_intrinsic']),'formal_prediction_allowed':False});ops=[]
 a=kb.tensor('a',(s['M'],s['K']),s['dtype']);b=kb.tensor('b',(s['N'],s['K']),s['dtype']);c=kb.tensor('c',(s['M'],s['N']),s['C_storage']);aa=kb.shared('a_shared',(s['bm'],s['bk']),s['dtype']);bb=kb.shared('b_shared',(s['bn'],s['bk']),s['dtype']);acc=kb.fragment('acc',(s['bm'],s['bn']),'fp32',carried=True);out=kb.fragment('out',(s['bm'],s['bn']),s['C_storage']);count=s['bm']*s['bn']
 w=ScalarWorkSpec('initialize',count,'cuda','fp32',0,1,attrs={'issue_unit':'cuda_instruction','pricing_mapping':'unvalidated_initialization'});spec=ElementwiseOpSpec('initialize',(TensorOperandSpec(acc.name,acc.shape,acc.dtype),),TensorResultSpec(acc.name,acc.shape,acc.dtype),(w,),compute_dtype='fp32',attrs={'constant':0})
 ops.append(kb.compute('zero_acc',spec,writes=[acc]))
 with kb.loop('kk',s['Ktiles']):
  ops.append(kb.sync('reuse_barrier'))
  ops.append(kb.copy(a['by','kk'],aa,engine='ldst',name='load_A'))
  ops.append(kb.copy(b['bx','kk'],bb,engine='ldst',name='load_B'))
  ops.append(kb.sync('ready_barrier'))
  ops.append(kb.gemm(aa,bb,acc,transpose_b=True,name='MACA_mma'))
 ops.append(kb.cast(acc,out,name='round_C'))
 ops.append(kb.copy(out,c['by','bx'],engine='ldst',name='store_C'))
 return kb.program(name='actual_dense_MACA_candidate'),ops

def independent_audit(base,snapshot,g):
 # Derive dimensions/trips/flags from the original TIR, never adapter parameters/construct.
 tree=ast.parse((base/'evidence/compilation/jit_00/tir.py').read_text());gemms=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and fn(n.func)=='gemm'];assert len(gemms)==1;call=gemms[0];m,n,k=[literal(x) for x in call.args[5:8]];assert fn(call.args[3].func)=='bool' and literal(call.args[3].args[0]) is False;assert literal(call.args[4].args[0]) is True
 loops=[n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and fn(n.iter.func)=='serial'];assert len(loops)==1;trips=literal(loops[0].iter.args[0]);buf=g['buffers'];K=buf['a']['shape'][1];assert trips*k==K
 launch=snapshot['launches'][0];assert launch['threads']==g['resources']['threads'];assert {x['name']:x['extent'] for x in launch['work_axes']}=={'by':g['resources']['grid_y'],'bx':g['resources']['grid_x']}
 ops=operations(snapshot);mma=next(x for x in ops if x['op_id']=='MACA_mma');spec=mma['spec'];assert (spec['m'],spec['n'],spec['k'])==(m,n,k);assert set(mma['reads'])=={'a_shared','b_shared','acc'}
 root=launch['body']['children'];lp=next(x for x in root if x['type']=='Loop');assert lp['trip_count']==trips
 comm=[x for x in lp['body']['children'] if x['type']=='Sync'];assert len(comm)==2
 code=(base/'evidence/compilation/compile_00/compile_input.maca').read_text();assert code.count('__syncthreads();')==2;assert '__builtin_mxc_mma_16x16x16' in code
 for op in ops:
  if op['type']=='Load':assert op['engine']=='ldst' and op['access']['tensor'] in ('a','b')
 loads={o['access']['tensor']:o for o in ops if o['type']=='Load'};assert loads['a']['access']['index_map']['work_axes']==['by','kk'];assert loads['b']['access']['index_map']['work_axes']==['bx','kk']
 store=next(o for o in ops if o['type']=='Store');assert store['access']['index_map']['work_axes']==['by','bx']
 import numpy as np
 rng=np.random.default_rng(109);A=rng.uniform(-.5,.5,(4,8)).astype(np.float32);B=rng.uniform(-.5,.5,(3,8)).astype(np.float32);got=np.zeros((4,3),np.float32)
 for j in range(8):got+=A[:,j,None]*B[None,:,j]
 np.testing.assert_allclose(got,A@B.T,rtol=1e-6,atol=1e-6)
 return {'status':'PASS_structural_mnk_transpose_addresses_barriers','scalar_tensor_FLOPs_per_CTA':2*m*n*k*trips,'MMA_per_Ktile_scope':'16x16x16 intrinsic semantic tile factors; LLVM/hardware dispatch cost not certified','padding_work':0,'C_casts_per_CTA':m*n,'barriers_per_CTA':2*trips,'independent_numerical_check':'bounded 4x3x8 CPU contraction, NOT full Program MMA intrinsic execution','Program_CPU':'NOT_RUN_full_MMA_interpreter','source_semantics_scope':'dense contraction/tile/transpose/loop/address structural proof; exact FP accumulation and physical swizzled SMEM costs remain unverified','node_mapping':[{'Program_node':'MACA_mma','TIR_line':call.lineno,'TIR_expression':expr(call),'TIR_sha256':sha(base/'evidence/compilation/jit_00/tir.py'),'IR_SSA':[{'id':x['id'],'line':x['line'],'file':x['file'],'sha256':x['sha256']} for f in g['IR']['functions'] for x in f['nodes'] if 'mma' in x['text']]}]}
