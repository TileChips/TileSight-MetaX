"""Original Conv1d compiler grammar and materialized weight identity."""
import ast,json,re,math,hashlib
from .contract_paths import CONTRACTS_DIR, frozen_conv_contract
from .parsers.static import tir_model,maca_model,host_model,UnsupportedSyntax
from .parsers.stage_selection import select
from .prod_contract import native_graph
from .additive_contract import c_tokens
from .depthwise_contract import dump_ast
from .pointwise_contract import wrapper_graph
RULE='m2.conv1d_im2col_bias/1';VERSION='compiled-conv1d-im2col-bias/1'
def need(ok,why):
 if not ok:raise UnsupportedSyntax('Conv1d: '+why)
def fixture_path(C,L,dt):return frozen_conv_contract(CONTRACTS_DIR/f'conv1d_{C}_{L}_{dt}.json')
def wrapper_functions(by):
 tree=ast.parse(by['conv1d_impl'].payload);cl=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='Conv1dKernel');fs={n.name:n for n in cl.body if isinstance(n,ast.FunctionDef)};forward=fs['forward'];weight=fs['_get_weight_flat']
 need(ast.unparse(forward.body[-1])=='return _launch(self, x, self._get_weight_flat(weight), bias=bias)','outer materialized argument order')
 transforms=[n for n in ast.walk(weight)if isinstance(n,ast.Assign)and isinstance(n.targets[0],ast.Name)and n.targets[0].id=='weight_flat'];need(len(transforms)==1 and ast.unparse(transforms[0].value)=='weight.permute(0, 2, 1).contiguous().view(self.c_out, self.k_total)','cannot prove OCiKW -> OKwCi materialization')
 common=next(n for n in ast.parse(by['conv_common'].payload).body if isinstance(n,ast.FunctionDef)and n.name=='_launch');op=next(n for n in ast.walk(ast.parse(by['wrapper_operator_leaf'].payload))if isinstance(n,ast.FunctionDef)and n.name=='_eager_forward');return [ast.dump(n,include_attributes=False)for n in (forward,weight,common,op)]
def bias_plan(ll,m):
 fn=ll['reachable'][0];defs={i['result']:i for i in fn['instructions']if i['result']};formal=fn['parameters'][m['parameters'].index('bias')]
 def roots(key,seen=()):
  if key==formal:return {'pointer:'+formal}
  if key in seen:raise ValueError('Conv1d bias dependency cycle')
  i=defs.get(key)
  if i is None:return set()
  if i['opcode']=='load':return {key}if 'pointer:'+formal in set().union(*(roots(o,seen+(key,))for o in i['operands']))else set()
  if i['opcode']not in {'getelementptr','bitcast','shl','zext','sext','trunc','call'}:return set()
  if i['opcode']=='call'and i['callees']!=('llvm.convert.from.fp16.f32',):return set()
  return set().union(*(roots(o,seen+(key,))for o in i['operands']))
 adds=[i for i in fn['instructions']if i['opcode']=='fadd'];need(len(adds)==64 and all(i['representation_type']=='float'for i in adds),'64 scalar FP32 bias results required');owners=[];values=[]
 for add in adds:
  choices=[(v,roots(v))for v in add['operands']];good=[(v,r)for v,r in choices if len(r)==1 and not next(iter(r)).startswith('pointer:')];need(len(good)==1 and any(defs.get(v,{}).get('opcode')=='extractelement'for v,r in choices if not r),'bias/accumulator SSA relation')
  values.append(good[0][0]);owners.append(next(iter(good[0][1])))
 order=list(dict.fromkeys(owners));need(all(len({values[i]for i,o in enumerate(owners)if o==owner})==1 for owner in order),'one admitted promoted value per proved reused load')
 for owner in order:
  lanes=[i for i,x in enumerate(owners)if x==owner];need(len({i//32 for i in lanes})==1,'native bias CSE crosses output rows')
 return {'load_ids':order,'lane_load_ids':owners,'promoted_values':values,'first_use_lanes':[owners.index(o)for o in order],'native_scalar_loads_per_thread':len(order),'source_scalar_outputs':64,'scope':'exact native SSA memory/promotion CSE; each original output retains its FP32 add'}
def model(bundle,reference_required=True):
 need(bundle.status=='ready','reader blocked');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});need(all(k in by for k in ('conv1d_impl','conv_common','tl_swizzle_header')),'frozen wrapper/common/swizzle evidence absent');st=select(bundle);need(len(st.stages)==1,'one original Conv1d core');t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=st.core.native;r=by['actual_config'].payload['resources'];x=t['buffers']['x'];N,C,L=x['shape'];dt=x['dtype'];need(N==1 and(C,L)in ((80,3000),(1,16000))and dt in {'float16','bfloat16'},'original public domain');O,Ktot=t['buffers']['weight_flat']['shape'];KW=Ktot//C;OL=t['buffers']['out']['shape'][-1];stride=1 if C==80 else 5;need((O,KW,OL)==((1280,3,2998)if C==80 else(512,10,3199)),'original contraction/spatial profile')
 tensors=by['inputs'].payload['tensors'];need([v['name']for v in tensors]==['x','weight','bias'],'public argument names');shapes={'x':(1,C,L),'weight':(O,C,KW),'bias':(O,)}
 for v in tensors:
  sh=shapes[v['name']];need(tuple(v['shape'])==sh and v['dtype']==dt and tuple(v['stride'])==tuple(math.prod(sh[i+1:])for i in range(len(sh))),'public type/shape/stride '+v['name'])
 need(st.core.grid==((OL+127)//128,O//64,1)and st.core.block==(128,1,1)and st.core.dynamic_shared_bytes==49152,'actual launch/resources');need(h['bindings']==(('bias','bias',0),('out','out',1),('weight_flat','weight_flat',2),('x','x',3))and h['public_order']==(('x',0),('weight_flat',1),('out',2),('bias',3)),'typed host/public root order')
 need(set(t['buffers'])=={'x','weight_flat','out','bias','weight_shared','data_shared','out_local','out_shared'}and t['buffers']['out']['shape']==(1,O,OL)and all(t['buffers'][b]['dtype']==dt for b in ('weight_flat','out','bias','weight_shared','data_shared','out_shared')),'closed buffer/type domain')
 for b,shape in [('weight_shared',(64,128)),('data_shared',(128,128)),('out_local',(64,128)),('out_shared',(64,128))]:need(t['buffers'][b]['shape']==shape,'source tile '+b)
 K=(Ktot+127)//128;need(len(m['barrier_lines'])==2*K+1 and next(v for v in m['private_arrays']if v['buffer']=='out_local')['elements']==64,'actual lower schedule/private fragment');need(by['compile_input'].payload==by['generated'].payload and len(ll['reachable'])==1,'compile-input/generated/helper conflict')
 for key,file in [('conv1d_impl','conv1d.py'),('conv_common','_common.py')]:need(by['source_hashes'].payload.get('src/tileops/kernels/convolution/'+file)==by[key].receipt.sha256==hashlib.sha256(by[key].payload.encode()).hexdigest(),'frozen wrapper identity '+file)
 need(len(by['resolved'].payload)==1 and by['resolved'].payload[0]['class'].endswith('.Conv1dKernel')and by['resolved'].payload[0]['source_sha256']==by['conv1d_impl'].receipt.sha256,'resolved wrapper source identity');need(by['tl_swizzle_header'].receipt.sha256==hashlib.sha256(by['tl_swizzle_header'].payload.encode()).hexdigest()=='a6eb2beec1fcf353ecef286de31c06114a250894e6160fc1dfed8201e92a20dc','swizzle source identity')
 need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66'and'LLVM version 19.1.3'in by['extraction'].payload['tools']['dis']['version'],'compiler domain')
 native=ll['reachable'][0]['instructions'];mma='llvm.mxc.mma.f32.16x16x16f16'if dt=='float16'else'llvm.mxc.mma.f32.16x16x2bf16';need(sum(mma in i['callees']for i in native)==128*K and sum('llvm.mxc.barrier'in i['callees']for i in native)==2*K+1,'native unrolled MMA/barrier composition')
 graphs={'TIR_AST':dump_ast(by['tir'].payload),'C_tokens':c_tokens(by['compile_input'].payload,m['symbol']),'native_graph':native_graph(ll['reachable'][0]),'host_source':re.sub(r'\s+',' ',by['host'].payload).strip(),'wrapper_functions':wrapper_functions(by)}
 if reference_required:
  fixture=json.loads(fixture_path(C,L,dt).read_text());need(fixture['schema']=='ts-c500.conv1d-compiler-contract/1'and all(fixture[k]==v for k,v in graphs.items()),'complete multi-source compiler graph conflict')
 return (by,t,m,h,ll,r),{'channels':C,'input_length':L,'outputs':O,'kernel':KW,'stride':stride,'output_length':OL,'k_total':Ktot,'k_tiles':K,'dtype':'fp16'if dt=='float16'else'bf16','grid':st.core.grid,'bias':bias_plan(ll,m),'graphs':graphs}
