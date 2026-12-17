"""Single-core NN64 NCHW/NCDHW convolution compiler domain, static only."""
import ast,json,re,math,hashlib
from .contract_paths import CONTRACTS_DIR, frozen_conv_contract
from .parsers.static import tir_model,maca_model,host_model,UnsupportedSyntax,name,literal
from .parsers.stage_selection import select
from .parsers.public_abi import tir_views
from .parsers.c_coordinates import guarded_lines
from .parsers.c_coordinate_ir import typed_coordinate,stride_components
from .prod_contract import native_graph
from .additive_contract import c_tokens
from .depthwise_contract import dump_ast
from .parsers.native_support import codec_slice,bf16_bias_round_pack_slice,bf16_round_pack_slice
RULE='m2.nchw64_gather_matrix/1';VERSION='compiled-nchw64-gather-matrix/1'
def need(ok,why):
 if not ok:raise UnsupportedSyntax('NCHW64: '+why)
def fixture_path(p):return frozen_conv_contract(CONTRACTS_DIR/('nchw64_'+'_'.join(map(str,(*p['input_shape'],p['outputs'],p['groups'])))+'_'+p['dtype']+'.json'))
def wrapper_functions(by,cls):
 tree=ast.parse(by['nchw_impl'].payload);cl=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name==cls);forward=next(n for n in cl.body if isinstance(n,ast.FunctionDef)and n.name=='forward');common=next(n for n in ast.parse(by['conv_common'].payload).body if isinstance(n,ast.FunctionDef)and n.name=='_launch');public_cls=by['invocation'].payload['op'].split('.')[-1];op=next(n for n in ast.parse(by['wrapper_operator_leaf'].payload).body if isinstance(n,ast.ClassDef)and n.name==public_cls);ops=[n for n in op.body if isinstance(n,ast.FunctionDef)and n.name=='_eager_forward'];need(len(ops)==1,'public eager wrapper ambiguity');return [ast.dump(v,include_attributes=False)for v in(forward,common,ops[0])]

def bias_plan(ll,m):
 fn=ll['reachable'][0];defs={i['result']:i for i in fn['instructions']if i['result']};formal=fn['parameters'][m['parameters'].index('bias')]
 def roots(key,seen=()):
  if key==formal:return {'pointer:'+formal}
  if key in seen:raise ValueError('NCHW64 bias SSA cycle')
  i=defs.get(key)
  if i is None:return set()
  if i['opcode']=='load':return {key}if 'pointer:'+formal in set().union(*(roots(o,seen+(key,))for o in i['operands']))else set()
  if i['opcode']not in {'getelementptr','bitcast','shl','zext','sext','trunc','call','fpext'}:return set()
  if i['opcode']=='call'and i['callees']!=('llvm.convert.from.fp16.f32',):return set()
  return set().union(*(roots(o,seen+(key,))for o in i['operands']))
 adds=[i for i in fn['instructions']if i['opcode']=='fadd'];need(len(adds)==32 and all(i['representation_type']=='float'for i in adds),'32 true FP32 bias outputs');owners=[];values=[]
 for add in adds:
  choices=[(v,roots(v))for v in add['operands']];good=[(v,r)for v,r in choices if len(r)==1 and not next(iter(r)).startswith('pointer:')];need(len(good)==1 and any(defs.get(v,{}).get('opcode')=='extractelement'for v,r in choices if not r),'FP32 accumulator/bias origin');owners.append(next(iter(good[0][1])));values.append(good[0][0])
 order=list(dict.fromkeys(owners));need(all(len({values[i]for i,o in enumerate(owners)if o==owner})==1 for owner in order),'native bias promotion not uniquely paired with load')
 for owner in order:need(len({i//16 for i,o in enumerate(owners)if o==owner})==1,'bias source reuse crosses output rows')
 return {'load_ids':order,'lane_load_ids':owners,'promoted_values':values,'first_use_lanes':[owners.index(o)for o in order],'scope':'actual native load/promotion CSE; 32 separate FP32 output sums'}

def coordinate_inventory(by,t,m,p):
 records=guarded_lines(by['compile_input'].payload);byline={v.line:v for v in records};bounds={'bx':(0,p['grid'][0]-1),'by':(0,p['grid'][1]-1),'bz':(0,p['grid'][2]-1),'tx':(0,127),**{v['variable']:(0,v['extent']-1)for v in m['loops']}}
 def parse(text):return typed_coordinate(text,bounds)
 # Every real read from x is tied to its exact C conditional and native loop.
 gathers={};destinations={}
 for rec in records:
  x=re.search(r'\bx\[(.*?)\]',rec.text)
  if x:
   loops=[v for v in rec.loops if v[1]==32];need(len(loops)==1,'actual gather loop domain ambiguity');gathers.setdefault(loops[0][0],[]).append({'line':rec.line,'address':parse(x[1]),'guards':tuple((parse(v),truth)for v,truth in rec.guards)})
  x=re.search(r'\(\((?:half_t|bfloat16_t)\*\)data_shared\)\[(.*?)\] =',rec.text)
  if x:
   loops=[v for v in rec.loops if v[1]==32];need(len(loops)==1,'actual shared gather loop ambiguity');destinations.setdefault(loops[0][0],[]).append({'line':rec.line,'address':parse(x[1])})
 need(len(gathers)==p['k_tiles']and set(gathers)==set(destinations),'complete unrolled K gather phases')
 # Actual weight storage may be scalar (odd K totals) or uint2. Keep the
 # physical vector width and derive row/column only by exact distributivity.
 from .parsers.copy_sites import named_storage_copy_sites
 rows=named_storage_copy_sites(by['compile_input'].payload,set(t['buffers'])|{v['buffer']for v in m['private_arrays']}|{'weight_flat','out_flat'});w=[];wd=[]
 for v in rows:
  if v['right']and v['right']['buffer']=='weight_flat':w.append(v)
  if v['left']and v['left']['buffer']=='weight_shared':wd.append(v)
 if not w:
  for rec in records:
   match=re.search(r'weight_flat\[(.*?)\]',rec.text)
   if match:w.append({'line':rec.line,'right':{'offset':parse(match[1]).expression,'bytes':2},'left':None})
   match=re.search(r'\(\((?:half_t|bfloat16_t)\*\)weight_shared\)\[(.*?)\] =',rec.text)
   if match:wd.append({'line':rec.line,'left':{'offset':parse(match[1]).expression,'bytes':2},'right':None})
 need(len(w)==len(wd)==p['k_tiles'],'complete actual weight load/staging phases');profiles=[]
 for phase,(src,dst)in enumerate(zip(w,wd)):
  loop=byline[src['line']].loops[-1];width=src['right']['bytes']//2;need(loop[1]*128*width==4096,'actual weight participant/vector geometry');row,col=stride_components(src['right']['offset'],p['k_total']);profiles.append({'source':src,'destination':dst,'loop':loop,'width':width,'row':row,'column':col})
 wg=profiles[0]['loop'];row=profiles[0]['row'];col=profiles[0]['column']
 return {'weight_profiles':profiles,'gathers':gathers,'gather_destinations':destinations,'weight':w,'weight_destinations':wd,'weight_loop':wg,'weight_row':row,'weight_column':col,'records':records,'bounds':bounds,'vector_rows':rows}

def model(bundle,reference_required=True):
 need(bundle.status=='ready','reader blocked');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});need(all(k in by for k in('nchw_impl','conv_common','tl_swizzle_header')),'frozen NCHW wrapper/common/swizzle evidence absent');st=select(bundle);need(len(st.stages)==1,'single measured NN64 core only');t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=st.core.native;r=by['actual_config'].payload['resources'];x=t['buffers']['x']['shape'];w=t['buffers']['weight']['shape'];out=t['buffers']['out']['shape'];D=len(x)-2;need(D in(2,3)and len(w)==len(out)==len(x),'NCHW/NCDHW public ranks');dt=t['buffers']['x']['dtype'];need(dt in('float16','bfloat16'),'true source dtype');G=x[1]//w[1];O=w[0];need(x[0]==out[0]==1 and out[1]==O and x[1]%w[1]==0 and O%G==0,'typed group/public shape');need((x,w,G)in(((1,3,112,112),(64,3,3,3),1),((1,3,16,112,112),(64,3,3,3,3),1),((1,128,28,28),(256,4,3,3),32)),'closed original spatial profiles')
 for ident in('weight_shared','data_shared','out_local','out_shared'):need(t['buffers'][ident]['shape']==(64,64),'source NN64 tile '+ident)
 g=[v for v in t['calls']if name(v.func)=='T.gemm'];need(len(g)==1 and[literal(v)for v in g[0].args[5:8]]==[64,64,64]and all(literal(g[0].args[i].args[0])is False for i in(3,4,9)),'actual NN64 carried matrix macro')
 Ktot=math.prod(w[1:]);K=(Ktot+63)//64;need(st.core.grid==((math.prod(out[2:])+63)//64,(O//G+63)//64,x[0]*G)and st.core.block==(128,1,1)and st.core.dynamic_shared_bytes==16384,'actual launch/resource geometry');need(len(m['barrier_lines'])==2*K+1 and next(v for v in m['private_arrays']if v['buffer']=='out_local')['elements']==32,'actual K/barrier/private geometry')
 ctor=by['invocation'].payload['constructor']
 def dims(key,default):
  v=ctor.get(key,default);return(v,)*D if type(v)is int else tuple(v)
 stride=dims('stride',1);pad=dims('padding',0);dilation=dims('dilation',1);need(len(stride)==len(pad)==len(dilation)==D and ctor.get('groups',1)==G,'recorded spatial/group configuration')
 for i in range(D):need((x[2+i]+2*pad[i]-dilation[i]*(w[2+i]-1)-1)//stride[i]+1==out[2+i],'spatial formula disagrees with actual output')
 def affine(n):
  if isinstance(n,ast.Constant)and type(n.value)is int:return {'':n.value}
  if isinstance(n,ast.Name):return {n.id:1}
  if isinstance(n,ast.BinOp)and isinstance(n.op,(ast.Add,ast.Sub)):
   a,b=affine(n.left),affine(n.right);out=dict(a);sign=-1 if isinstance(n.op,ast.Sub)else 1
   for k,v in b.items():out[k]=out.get(k,0)+sign*v
   return {k:v for k,v in out.items()if v}
  if isinstance(n,ast.BinOp)and isinstance(n.op,ast.Mult):
   if isinstance(n.left,ast.Constant):return{k:v*n.left.value for k,v in affine(n.right).items()}
   if isinstance(n.right,ast.Constant):return{k:v*n.right.value for k,v in affine(n.left).items()}
  raise UnsupportedSyntax('source stencil is not a closed integer affine coordinate')
 fields=[('id_','od','kd')]if D==3 else[];fields += [('ih','oh','kh'),('iw','ow','kw')]
 for i,(target,ov,kv)in enumerate(fields):
  expressions=[n.value for n in ast.walk(t['function'])if isinstance(n,ast.AnnAssign)and isinstance(n.target,ast.Name)and n.target.id==target];need(len(expressions)==1,'source stencil coordinate ambiguity '+target);expected={ov:stride[i],kv:dilation[i]}
  if pad[i]:expected['']=-pad[i]
  need(affine(expressions[0])==expected,'recorded stride/padding/dilation disagrees with actual compiled TIR '+target)
 tensors=by['inputs'].payload['tensors'];has_bias='bias'in t['buffers'];need([v['name']for v in tensors]==['x','weight']+(['bias']if has_bias else[]),'actual public order')
 for v in tensors:
  shape=x if v['name']=='x'else w if v['name']=='weight'else(O,);need(tuple(v['shape'])==shape and v['dtype']==dt and tuple(v['stride'])==tuple(math.prod(shape[i+1:])for i in range(len(shape))),'public shape/dtype/stride')
 public,views,workspace=tir_views(by['tir'].payload);need(not workspace and all(v['kind']in('public_root','public_view','lowered_pointer_to_public_root')for v in st.core.ABI['bindings']),'only direct public data-root/contiguous views');need({v['backing']for v in st.core.ABI['bindings']}=={'x','weight','out'}|({'bias'}if has_bias else set()),'actual core public backing set')
 for ident in('weight','out','bias'):
  if ident in t['buffers']:need(t['buffers'][ident]['dtype']==dt,'source storage precision conflict')
 file='conv3d.py'if D==3 else'conv2d.py'
 for key,f in [('nchw_impl',file),('conv_common','_common.py')]:need(by['source_hashes'].payload.get('src/tileops/kernels/convolution/'+f)==by[key].receipt.sha256==hashlib.sha256(by[key].payload.encode()).hexdigest(),'frozen wrapper identity '+f)
 resolved=by['resolved'].payload;need(len(resolved)==1 and resolved[0]['source_sha256']==by['nchw_impl'].receipt.sha256,'actual resolved wrapper source');cls=resolved[0]['class'].split('.')[-1];wrapper=wrapper_functions(by,cls)
 need(by['tl_swizzle_header'].receipt.sha256==hashlib.sha256(by['tl_swizzle_header'].payload.encode()).hexdigest()=='a6eb2beec1fcf353ecef286de31c06114a250894e6160fc1dfed8201e92a20dc','row rasterization identity');need(by['compile_input'].payload==by['generated'].payload and len(ll['reachable'])==1,'actual/generated/helper conflict');need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66'and'LLVM version 19.1.3'in by['extraction'].payload['tools']['dis']['version'],'compiler domain')
 native=ll['reachable'][0]['instructions'];mma='llvm.mxc.mma.f32.16x16x16f16'if dt=='float16'else'llvm.mxc.mma.f32.16x16x2bf16';native_mma=sum(mma in v['callees']for v in native);need(native_mma%(16*K)==0 and native_mma//(16*K)in(1,2)and sum('llvm.mxc.barrier'in v['callees']for v in native)==2*K+1,'complete native static K16/MMA/barrier composition');A_groups=native_mma//(16*K)
 p={'input_shape':x,'weight_shape':w,'output_shape':out,'outputs':O,'groups':G,'group_channels':w[1],'group_outputs':O//G,'rank':D,'kernel':w[2:],'stride':stride,'padding':pad,'dilation':dilation,'k_total':Ktot,'k_tiles':K,'dtype':'fp16'if dt=='float16'else'bf16','has_bias':has_bias,'grid':st.core.grid,'views':views,'ABI':st.core.ABI,'bias':bias_plan(ll,m)if has_bias else None}
 live=tuple(l for l in range(32)if any(tx//64*32+l//16*16+tx%16<p['group_outputs']for tx in range(128)));p['live_output_lanes']=live;p['A_groups']=A_groups;p['matrix_m']=32*A_groups;p['retained_source_rows']=tuple(cohort*32+group*16+lane for cohort in range(2)for group in range(A_groups)for lane in range(16));need(live==tuple(range(A_groups*16)),'native MMA live groups disagree with source output eligibility')
 if dt=='float16':
  support=codec_slice(native);p['codec_mode']='packed_fp16'if support else'direct_fp16'
 else:
  support=bf16_bias_round_pack_slice(native,len(live))if has_bias else bf16_round_pack_slice(native,len(live));p['codec_mode']='packed_bf16'if support else'direct_bf16'
 mm=[v for v in native if mma in v['callees']];mmids={v['result']for v in mm};children={key:[]for key in mmids};roots=[]
 for ins in mm:
  prev=ins['operands'][-1]if ins['operands']else None
  if prev in mmids:children[prev].append(ins['result'])
  else:need('zeroinitializer'in ins['text'],'matrix carry root is not the actual FP32 zero');roots.append(ins['result'])
 need(len(roots)==A_groups*4 and all(len(v)<=1 for v in children.values()),'matrix accumulator component/fork mismatch')
 lengths=[]
 for root in roots:
  depth=1;seen={root};cur=root
  while children[cur]:
   cur=children[cur][0];need(cur not in seen,'matrix carry cycle');seen.add(cur);depth+=1
  lengths.append(depth)
 need(all(v==4*K for v in lengths),'complete inner/outer FP32 MMA carry chains differ');p['matrix_carry_proof']={'components':len(roots),'K16_steps_per_component':lengths,'accumulation_representation':'<4 x float>','roots':'literal FP32 zero','all_native_MMA_covered':sum(lengths)==len(mm)}
 p['codec_instructions']=support;p['zero_conversions']=tuple(v for v in native if 'llvm.mxc.cvt.f32tobf16'in v['callees']and'float 0.000000e+00)'in v['text']);need(len(p['zero_conversions'])<2,'ambiguous BF16 zero materialization sites')
 from .parsers.native_flow import once_on_all_completions
 p['zero_conversion_proof']=once_on_all_completions(ll['reachable'][0],p['zero_conversions'][0])if p['zero_conversions']else None
 if not support:
  intrinsic='llvm.convert.to.fp16.f32'if dt=='float16'else'llvm.mxc.cvt.f32tobf16';defs={v['result']:v for v in native if v['result']};conv=[v for v in native if intrinsic in v['callees']];p['direct_conversions']=tuple(v for v in conv if len(v['operands'])==1 and defs[v['operands'][0]]['opcode']in({'fadd'}if has_bias else{'extractelement'}));p['zero_conversions']=tuple(v for v in conv if v not in p['direct_conversions']);need(len(p['direct_conversions'])==len(live)and all('float 0.000000e+00)'in v['text']for v in p['zero_conversions']),'complete direct source scalar conversion closure')
 graphs={'TIR_AST':dump_ast(by['tir'].payload),'C_tokens':c_tokens(by['compile_input'].payload,m['symbol']),'native_graph':native_graph(ll['reachable'][0]),'host_source':re.sub(r'\s+',' ',by['host'].payload).strip(),'wrapper_functions':wrapper}
 if reference_required:
  f=json.loads(fixture_path(p).read_text());need(f['schema']=='ts-c500.nchw64-compiler-contract/1'and all(f[k]==v for k,v in graphs.items()),'complete original multi-source compiler graph conflict')
 p['graphs']=graphs;p['coordinates']=coordinate_inventory(by,t,m,p);return(by,t,m,h,ll,r),p
