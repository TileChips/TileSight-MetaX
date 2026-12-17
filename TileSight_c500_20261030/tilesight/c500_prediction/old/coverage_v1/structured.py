"""Static TIR -> explicit source-stage macro Program, with byte-stream normalization.
No generated code is executed. Real tensor schemas/index expressions are retained.
Accounting tokens represent data dependencies, not expanded physical global tensors.
"""
import ast,math,json,operator
from collections import Counter
from dataclasses import replace
from .common import *
from .policy import all_ops
DT={'float':'fp32','float16':'fp16','bfloat16':'bf16','float32':'fp32','float64':'fp64','int8':'int8','uint8':'uint8','int16':'int16','uint16':'uint16','int32':'int32','uint32':'uint32','int64':'int64','uint64':'uint64','bool':'bool'}
BITS={'fp16':16,'bf16':16,'fp32':32,'fp64':64,'int8':8,'uint8':8,'int16':16,'uint16':16,'int32':32,'uint32':32,'int64':64,'uint64':64,'bool':8}
SFU={'exp','exp2','log','__log','log2','sqrt','rsqrt','sin','cos','tanh','erf','pow','fmod','copysign'}
BIN={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'div',ast.FloorDiv:'floor_div',ast.Mod:'mod',ast.BitAnd:'bit_and',ast.BitOr:'bit_or',ast.BitXor:'bit_xor',ast.LShift:'shift_left',ast.RShift:'shift_right',ast.Pow:'pow'}
def fn(x):return x.attr if isinstance(x,ast.Attribute) else x.id if isinstance(x,ast.Name) else ast.unparse(x)
def lit(x):return ast.literal_eval(x)
def shape(x):return tuple(int(v) for v in lit(x))
def integer(x):
 if isinstance(x,ast.Constant):return int(x.value)
 if isinstance(x,ast.BinOp):return {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}[type(x.op)](integer(x.left),integer(x.right))
 raise ValueError('nonconstant domain '+ast.unparse(x))

def extract(source,admission):
 text=(source/'evidence/compilation/jit_00/tir.py').read_text();tree=ast.parse(text);buffers={};scalars={};events=[];sourcehash=sha(source/'evidence/compilation/jit_00/tir.py')
 for n in ast.walk(tree):
  if not isinstance(n,(ast.Assign,ast.AnnAssign)):continue
  t=n.targets[0] if isinstance(n,ast.Assign) else n.target;v=n.value
  if isinstance(t,ast.Name) and isinstance(v,ast.Call) and fn(v.func) in ('match_buffer','sblock_alloc_buffer','alloc_buffer','Buffer'):
   f=fn(v.func);idx=1 if f=='match_buffer' else 0;sh=shape(v.args[idx]);d=DT[lit(v.args[idx+1])] if len(v.args)>idx+1 else 'fp32';kw={k.arg:k.value for k in v.keywords};scope=lit(kw['scope']) if 'scope' in kw else 'global' if f in ('match_buffer','Buffer') else 'local.fragment'
   buffers[t.id]={'shape':sh,'dtype':d,'scope':scope,'global':scope=='global','line':n.lineno,'definition':ast.unparse(v),'view_of':ast.unparse(kw['data']) if 'data' in kw else None}
 roots=[n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and fn(n.iter.func)=='thread_binding' and any(k.arg=='thread' and lit(k.value)=='blockIdx.x' for k in n.iter.keywords)]
 overlay=read(source/'launches_overlay_v1/launches.overlay.json') if (source/'launches_overlay_v1/launches.overlay.json').exists() else None
 ordinal=overlay['selected_core_ordinal'] if overlay else 0;root=roots[ordinal];r=overlay['recorded_core_resources'] if overlay else {'threads':read(source/'independent_evidence.json')['threads'],'grid_x':read(source/'independent_evidence.json')['grid'],'grid_y':1,'grid_z':1}
 if overlay and overlay['inputs']['tir_sha256']!=sourcehash:raise ValueError('core overlay TIR drift')
 threadvars={n.target.id for n in ast.walk(root) if isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and fn(n.iter.func)=='thread_binding' and any(k.arg=='thread' and str(lit(k.value)).startswith('threadIdx.') for k in n.iter.keywords)}
 explicit_threads=bool(threadvars & {n.id for n in ast.walk(root) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)})
 raw_local=any(b['scope']=='local' for b in buffers.values())
 def physical_count(count,ctx):
  logical_parallel=any(x.get('domain','').startswith('T.parallel') for x in ctx)
  return count*r['threads'] if explicit_threads and not logical_parallel and (raw_local or not any(isinstance(x,ast.For) and isinstance(x.iter,ast.Call) and fn(x.iter.func)=='parallel' for x in ast.walk(root))) else count
 def add(kind,n,count,reads=(),writes=(),**kw):
  events.append({'id':'stage_'+str(len(events)),'kind':kind,'line':n.lineno,'column':n.col_offset,'expression':ast.unparse(n),'dynamic_multiplier_per_CTA':count,'reads':list(dict.fromkeys(reads)),'writes':list(dict.fromkeys(writes)),'source':{'file':'source/evidence/compilation/jit_00/tir.py','sha256':sourcehash,'line':n.lineno,'column':n.col_offset},**kw})
 def expr(n,count,work,loads):
  def emit(op,d,engine='cuda',mult=1,**attrs):work.append({'op_class':op,'dtype':d,'engine':engine,'count':count*mult,'source_expression':ast.unparse(n),'line':n.lineno,'column':n.col_offset,**attrs})
  if isinstance(n,ast.Constant):return 'bool' if isinstance(n.value,bool) else 'int32' if isinstance(n.value,int) else 'fp32'
  if isinstance(n,ast.Name):
   if n.id in scalars:loads.append({'buffer':'scalar_'+n.id,'index':None,'count':count,'line':n.lineno,'dtype':scalars[n.id]})
   return scalars.get(n.id,'int32')
  if isinstance(n,ast.Subscript):
   b=fn(n.value)
   if b not in buffers:raise ValueError('unknown buffer '+b)
   loads.append({'buffer':b,'index':ast.unparse(n.slice),'count':count,'line':n.lineno,'dtype':buffers[b]['dtype']});return buffers[b]['dtype']
  if isinstance(n,ast.BinOp):
   a=expr(n.left,count,work,loads);b=expr(n.right,count,work,loads);d='fp64' if 'fp64' in (a,b) else 'fp32' if 'fp32' in (a,b) else a if a==b else a if a in ('fp16','bf16') else b
   if d=='bf16':emit('convert','fp32',mult=2,scope='implicit BF16 source arithmetic widening');emit(BIN[type(n.op)],'fp32');emit('convert','fp32',scope='implicit BF16 RNE packing proxy');return d
   emit(BIN[type(n.op)],d,'sfu' if isinstance(n.op,ast.Pow) else 'cuda');return d
  if isinstance(n,ast.UnaryOp):
   d=expr(n.operand,count,work,loads);f={ast.USub:'neg',ast.UAdd:'identity',ast.Not:'logical_not',ast.Invert:'bit_not'}[type(n.op)];emit(f,d);return 'bool' if f=='logical_not' else d
  if isinstance(n,ast.Compare):
   a=expr(n.left,count,work,loads)
   for c in n.comparators:expr(c,count,work,loads)
   emit('compare',a,mult=len(n.ops),predicates=[type(x).__name__ for x in n.ops]);return 'bool'
  if isinstance(n,ast.BoolOp):
   for v in n.values:expr(v,count,work,loads)
   emit('logical_and' if isinstance(n.op,ast.And) else 'logical_or','bool',mult=len(n.values)-1);return 'bool'
  if isinstance(n,ast.IfExp):
   expr(n.test,count,work,loads);d=expr(n.body,count,work,loads);expr(n.orelse,count,work,loads);emit('select',d);return d
  if isinstance(n,ast.Call):
   f=fn(n.func)
   if f in DT:
    d=DT[f]
    if len(n.args)==1 and isinstance(n.args[0],ast.Constant):return d
    a=expr(n.args[0],count,work,loads)
    if a!=d:emit('convert','fp32',execution_from=a,execution_to=d)
    return d
   if f=='Cast':
    d=DT[lit(n.args[0])];a=expr(n.args[1],count,work,loads)
    if a!=d:emit('convert','fp32',execution_from=a,execution_to=d)
    return d
   if f=='infinity':return DT[lit(n.args[0])]
   if f=='shfl_xor_sync':
    ds=[expr(a,count,work,loads) for a in n.args];emit('shuffle',ds[1]);return ds[1]
   if f=='call_extern':
    d=DT[lit(n.args[0])];intrinsic=lit(n.args[1]);[expr(a,count,work,loads) for a in n.args[2:]];emit('extern',d,intrinsic=intrinsic,coverage='actual named scalar extern issue proxy');return d
   ds=[expr(a,count,work,loads) for a in n.args];d=ds[1] if f=='if_then_else' else ds[0] if ds else 'fp32';op={'if_then_else':'select','__log':'log','nearbyint':'round','abs':'fabs','bitwise_and':'bit_and','bitwise_or':'bit_or','bitwise_xor':'bit_xor'}.get(f,f)
   if f=='if_then_else':emit(op,d)
   elif f in SFU:emit(op,d,'sfu',intrinsic=f)
   elif f in ('max','min','floor','ceil','round','nearbyint','trunc','fabs','abs','isnan','isinf','bitwise_and','bitwise_or','bitwise_xor','shift_left','shift_right'):emit(op,d)
   else:raise ValueError('unimplemented data expression '+f)
   return 'bool' if f in ('isnan','isinf') else d
  raise ValueError('unsupported data AST '+type(n).__name__)
 def load_events(loads,n):
  for a in loads:
   if a['buffer'] in buffers and buffers[a['buffer']]['global']:add('load',n,a['count'],reads=[a['buffer']],access=a,bytes=a['count']*BITS[a['dtype']]/8)
 def region(n):
  if not isinstance(n,ast.Call) or fn(n.func)!='region':raise ValueError('expected explicit TIR region')
  return fn(n.args[0].value),math.prod(integer(x) for x in n.args[2:]),[integer(x) for x in n.args[2:]],ast.unparse(n.args[0].slice)
 def walk(statements,count=1,ctx=()):
  for n in statements:
   if isinstance(n,ast.For):
    f=fn(n.iter.func);args=n.iter.args
    if f=='thread_binding':trips=1
    elif f=='grid':trips=math.prod(integer(x) for x in args)
    elif len(args)==1:trips=integer(args[0])
    else:trips=len(range(*(integer(x) for x in args)))
    if trips<=0:continue
    walk(n.body,count*trips,ctx+({'line':n.lineno,'domain':ast.unparse(n.iter),'trips':trips,'thread_binding_multiplier_omitted':f=='thread_binding'},))
   elif isinstance(n,ast.With):walk(n.body,count,ctx)
   elif isinstance(n,ast.If):
    work=[];loads=[];expr(n.test,physical_count(count,ctx),work,loads);load_events(loads,n)
    if work:add('compute',n,count,reads=[x['buffer'] for x in loads],work=work,context=list(ctx),role='control_predicate')
    walk(n.body,count,ctx+({'condition':ast.unparse(n.test),'branch':'true','policy':'conservative both branches'},));walk(n.orelse,count,ctx+({'condition':ast.unparse(n.test),'branch':'false','policy':'conservative both branches'},))
   elif isinstance(n,(ast.Assign,ast.AnnAssign,ast.AugAssign)):
    target=n.targets[0] if isinstance(n,ast.Assign) else n.target;v=n.value
    if isinstance(v,ast.Call) and fn(v.func) in ('match_buffer','sblock_alloc_buffer','alloc_buffer','Buffer','handle'):continue
    count_data=physical_count(count,ctx)
    work=[];loads=[];d=expr(v,count_data,work,loads)
    if isinstance(n,ast.AugAssign):
     expr(target,count_data,work,loads);work.append({'op_class':BIN[type(n.op)],'dtype':d,'engine':'cuda','count':count_data,'line':n.lineno,'column':n.col_offset,'source_expression':ast.unparse(n)})
    load_events(loads,n);reads=[x['buffer'] for x in loads];writes=[]
    if isinstance(target,ast.Name):scalars[target.id]=d;writes=['scalar_'+target.id]
    elif isinstance(target,ast.Subscript):
     b=fn(target.value);writes=[b];td=buffers[b]['dtype']
     if d!=td:work.append({'op_class':'convert','dtype':'fp32','engine':'cuda','count':count_data,'execution_from':d,'execution_to':td,'line':n.lineno,'column':n.col_offset,'source_expression':ast.unparse(v),'scope':'implicit store cast'})
    else:raise ValueError('unhandled assignment target')
    if not work:work=[{'op_class':'identity','dtype':d,'engine':'cuda','count':count_data,'line':n.lineno,'column':n.col_offset,'source_expression':ast.unparse(v),'scope':'source value assignment issue proxy, no fake FLOPs'}]
    add('compute',n,count_data,reads,writes,work=work,context=list(ctx),execution_dtype=d)
    if isinstance(target,ast.Subscript) and buffers[b]['global']:add('store',n,count_data,reads=[b],writes=[b],access={'buffer':b,'index':ast.unparse(target.slice),'dtype':td,'count':count_data},bytes=count_data*BITS[td]/8)
   elif isinstance(n,ast.Expr) and isinstance(n.value,ast.Call):
    c=n.value;f=fn(c.func)
    if f in ('reads','writes','sblock_attr','attr','loop_break'):continue
    if f=='fill':
     b,num,sh,start=region(c.args[0]);add('compute',n,count,writes=[b],work=[{'op_class':'initialize','count':count*num,'dtype':buffers[b]['dtype'],'engine':'cuda','source_expression':ast.unparse(c),'line':n.lineno,'column':n.col_offset}],context=list(ctx),initial_value=ast.unparse(c.args[1]));continue
    if f=='copy':
     a,num,sh,start=region(c.args[0]);b,nb,bs,end=region(c.args[1]);amount=max(num,nb)*count
     if buffers[a]['global']:add('load',n,amount,reads=[a],writes=[b],access={'buffer':a,'index':start,'region_shape':sh,'dtype':buffers[a]['dtype'],'count':amount},bytes=amount*BITS[buffers[a]['dtype']]/8,context=list(ctx))
     elif buffers[b]['global']:add('store',n,amount,reads=[a],writes=[b],access={'buffer':b,'index':end,'region_shape':bs,'dtype':buffers[b]['dtype'],'count':amount},bytes=amount*BITS[buffers[b]['dtype']]/8,context=list(ctx))
     else:add('compute',n,amount,reads=[a],writes=[b],work=[{'op_class':'convert' if buffers[a]['dtype']!=buffers[b]['dtype'] else 'identity','count':amount,'dtype':'fp32','engine':'cuda','source_expression':ast.unparse(c),'line':n.lineno,'column':n.col_offset}],context=list(ctx),local_copy=True)
     continue
    if f=='reduce':
     a,num,sh,_=region(c.args[0]);b,nb,bs,_=region(c.args[1]);axis=integer(c.args[3]);extent=sh[axis];rows=num//extent;reducer=lit(c.args[2]);op={'sum':'add','max':'max','min':'min'}[reducer] if extent>1 else 'identity'
     add('compute',n,count,reads=[a],writes=[b],work=[{'op_class':op,'count':count*rows*max(1,extent-1),'dtype':buffers[a]['dtype'],'engine':'cuda','source_expression':ast.unparse(c),'line':n.lineno,'column':n.col_offset}],context=list(ctx),reduction={'reducer':reducer,'axis':axis,'extent':extent,'rows':rows,'input_shape':sh,'output_shape':bs,'initialization':ast.unparse(c.args[4]) if len(c.args)>4 else None,'policy':'R1 fixed source padded balanced tree, not final native exchange count'})
     add('sync',n,count*math.ceil(math.log2(extent)) if extent>1 else count,communication='assumed balanced reduction tree exchange depth',context=list(ctx));continue
    if f=='gemm':
     a,_,sa,_=region(c.args[0]);b,_,sb,_=region(c.args[1]);z,_,sz,_=region(c.args[2]);m,nn,k=[integer(x) for x in c.args[5:8]]
     add('gemm',n,count,reads=[a,b,z],writes=[z],mnk=[m,nn,k],a_dtype=buffers[a]['dtype'],b_dtype=buffers[b]['dtype'],out_dtype=buffers[z]['dtype'],transposeA=ast.unparse(c.args[3]),transposeB=ast.unparse(c.args[4]),context=list(ctx))
     add('sync',n,count*2,communication='two positive ready/reuse exchanges per source MMA tile; fixed serialized pipeline proxy',context=list(ctx));continue
    if f=='tvm_storage_sync':add('sync',n,count,communication=ast.unparse(c),context=list(ctx));continue
    if f=='im2col':
     a,_,sa,start=region(c.args[0]);b,num,sb,_=region(c.args[1]);add('load',n,count*num,reads=[a],writes=[b],access={'buffer':a,'index':ast.unparse(c),'region_shape':sa,'dtype':buffers[a]['dtype'],'count':count*num},bytes=count*num*BITS[buffers[a]['dtype']]/8,context=list(ctx),gather='native im2col into local shared, no materialized global im2col');continue
    raise ValueError('unimplemented statement '+f)
   elif isinstance(n,(ast.Pass,ast.FunctionDef)):continue
   else:raise ValueError('unhandled source statement '+type(n).__name__)
 walk([root])
 index_names={x.id for n in ast.walk(root) if isinstance(n,ast.Subscript) for x in ast.walk(n.slice) if isinstance(x,ast.Name)}
 assignments={n.target.id:n.value for n in ast.walk(root) if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name)}
 for _ in range(len(assignments)+1):
  before=len(index_names)
  for k,v in assignments.items():
   if k in index_names:index_names.update(x.id for x in ast.walk(v) if isinstance(x,ast.Name))
  if len(index_names)==before:break
 for e in events:
  scalar_names=[x[7:] for x in e['writes'] if x.startswith('scalar_')]
  e['arithmetic_role']='index' if scalar_names and all(x in index_names for x in scalar_names) else 'control' if e.get('role')=='control_predicate' else 'data'
  for w in e.get('work',[]):w['arithmetic_role']=e['arithmetic_role']
 return {'schema':'coverage.source-model.v1','case':admission['case'],'source_TIR_sha256':sourcehash,'resources':r,'buffers':buffers,'events':events,'core_stage':overlay['stages'][ordinal] if overlay else {'ordinal':0,'TIR_line':root.lineno},'auxiliary_stages':[x for x in overlay['stages'] if x['activity_role']!='core'] if overlay else [],'source_domain_policy':'W1; each source non-thread loop multiplied once; full source branches charged without SSA/CSE claims','scope':'executable source expressions and counted macro lowering; source AST never eval/exec; no final ISA cost claim'}

def build(source,admission,destination=None):
 from tilesight import KernelBuilder,program_to_snapshot,program_from_snapshot
 from tilesight.modeling.ops.schema import ScalarWorkSpec,ElementwiseOpSpec,TensorOperandSpec,TensorResultSpec,GemmOpSpec
 from tilesight.modeling.program.contract import Load,Store,Sequence
 model=extract(source,admission);events=model['events'];r=model['resources'];grid={k:r.get(v,1) for k,v in [('bx','grid_x'),('by','grid_y'),('bz','grid_z')]};kb=KernelBuilder('actual_core',grid=grid,threads=r['threads'],residency='auto',metadata={'policy':'coverage-assumptions-v1','physical_resources_json':json.dumps(r,sort_keys=True),'actual_source_core':model['core_stage'].get('symbol','frozen actual core')});tokens={}
 names=set(model['buffers'])|{x for e in events for x in e['reads']+e['writes']}
 for name in sorted(names):
  d=model['buffers'].get(name,{}).get('dtype','fp32');d=d if d not in ('int16','uint16','uint32','uint64') else 'int32'
  tokens[name]=kb.fragment('dependency_'+name,(1,),d,carried=True)
 normalization={};node_map=[]
 for e in events:
  ins=[tokens[x] for x in e['reads']];outs=[tokens[x] for x in e['writes']];out=outs[0] if outs else ins[0] if ins else next(iter(tokens.values()));name=e['id'];kind=e['kind']
  if kind=='sync':
   # One Sync carrying total positive source-domain count via a legal serial loop.
   with kb.loop(name+'_repetitions',max(1,int(e['dynamic_multiplier_per_CTA']))):kb.sync(name,kind='barrier')
  elif kind=='gemm':
   a,b,z=e['reads'][0],e['reads'][1],e['writes'][0];m,n,k=e['mnk'];spec=GemmOpSpec(op_id=name,m=m,n=n,k=k,batch=int(e['dynamic_multiplier_per_CTA']),a_storage_dtype=e['a_dtype'],b_storage_dtype=e['b_dtype'],result_storage_dtype=e['out_dtype'],compute_dtype=e['a_dtype'],accumulation_dtype='fp32',attrs={'source_expression':e['expression'],'source_line':e['line'],'native_MMA':'MACA actual compiled tensor path; not CUDA TMA/WGMMA','model_schedule':'source repeated work aggregated serial, exact tile metadata retained'})
   kb.compute(name,spec,reads=ins,writes=outs,engine='tensor')
  else:
   work=e.get('work') or [{'op_class':'identity','count':1,'dtype':'fp32','engine':'cuda'}];ws=[]
   for w in work:
    f=w['op_class'];d=w['dtype'];engine=w['engine'];d=d if d not in ('int16','uint16','uint32','uint64') else 'int32'
    if f=='shuffle':continue
    ws.append(ScalarWorkSpec(f,w['count'],engine,d,1. if f in ('add','sub','mul') and w.get('arithmetic_role')=='data' else 0.,1.,attrs={'issue_unit':'sfu_op' if engine=='sfu' else 'cuda_instruction','rule':'W1','source_line':w.get('line',e['line']),'expression':w.get('source_expression',e['expression'])}))
   if not ws:ws=[ScalarWorkSpec('identity',1,'cuda','fp32',0.,1.,attrs={'issue_unit':'cuda_instruction'})]
   spec=ElementwiseOpSpec(name,tuple(TensorOperandSpec(b.name,b.shape,b.dtype) for b in ins) or (TensorOperandSpec(out.name,out.shape,out.dtype),),TensorResultSpec(out.name,out.shape,out.dtype),tuple(ws),compute_dtype=out.dtype,attrs={'source_expression':e['expression'],'source_line':e['line'],'source_sha256':model['source_TIR_sha256'],'source_stage_json':json.dumps(e,sort_keys=True),'macro_scope':'each source expression separately; expression work counted, no whole operator placeholder','token_scope':'one dependency token per actual buffer, NOT a physical allocation or virtual expanded input'})
   op=kb.compute(name,spec,reads=ins,writes=outs)
   if kind in ('load','store'):normalization[op.op_id]=e
   if any(w['op_class']=='shuffle' for w in work):
    with kb.loop(name+'_exchange_count',max(1,int(e['dynamic_multiplier_per_CTA']))):kb.sync(name+'_shuffle',kind='barrier')
  node_map.append({'Program_node':name,'source':e['source'],'expression':e['expression'],'dependencies':e['reads'],'outputs':e['writes'],'count_basis':e.get('context',[]),'normalized_work':e.get('work'),'kind':kind})
 p=kb.program(name='coverage_actual_core')
 # Official contract normalization of byte-stream endpoints. Public builder creates
 # the dependency graph; official Load/Store represent traffic-only global moves.
 # Scalar placeholder spec is REMOVED, not charged in addition to the move.
 def norm(x):
  if getattr(x,'op_id',None) in normalization:
   e=normalization[x.op_id];rd=e['kind']=='load';cls=Load if rd else Store
   return cls(op_id=x.op_id,source='global' if rd else 'register',destination='register' if rd else 'global',engine='ldst',bytes=e['bytes'],reads=x.reads,writes=x.writes,actor='compute',metadata={'real_tensor_identity':e['access']['buffer'],'real_tensor_schema':json.dumps(model['buffers'][e['access']['buffer']],sort_keys=True),'native_access_expression':json.dumps(e['access'],sort_keys=True),'rule':'A1','source_line':e['line'],'contract_normalization':'Builder stage Compute -> official byte-stream Load/Store; placeholder arithmetic removed'})
  if isinstance(x,Sequence):return replace(x,children=tuple(norm(c) for c in x.children))
  if hasattr(x,'body'):return replace(x,body=norm(x.body))
  return x
 p=replace(p,launches=tuple(replace(l,body=norm(l.body)) for l in p.launches));snap=program_to_snapshot(p);assert program_to_snapshot(program_from_snapshot(snap))==snap
 destination=destination or source.parent;dump(destination/'source_execution_model.json',model);dump(destination/'node_evidence_mapping.json',{'nodes':node_map,'binding_source':'source source_execution_graph.bindings + launches overlay actual host ABI; public/wrapper evidence retained','SSA_proof':'target IR bounded in overlay; complete dynamic SSA not claimed; W1 fixed source policy'})
 dump(destination/'contract_normalization.json',{'official_Builder_used':True,'official_contract_roundtrip':'PASS','global_move_nodes':list(normalization),'rule':'A1','placeholder_compute_cost_removed':True,'byte_stream_API':'official Load/Store access=None bytes + Context.TrafficAssumption; all constructors/Program validation active','accounting_fragments':'dependency tokens only; actual full buffer schemas and MCPTI resource values retained independently; occupancy auto1'})
 if not events or not any(e['kind'] in ('compute','gemm') for e in events):raise ValueError('source macro graph has no actual mathematical stages')
 return p,{'adapter':'structured-source-stage-v1','assumption_tags':['A1','W1','S1']+(['R1','C1'] if any('reduction' in e for e in events) else []),'source_model_sha256':sha(destination/'source_execution_model.json'),'basic_math_scope':'actual typed AST operators, casts, branch predicates, source dependences, reduction/GEMM regions retained; bounded CPU source receipts retained when available; no final device numeric/ISA claim','core_symbol':model['core_stage'].get('symbol'),'auxiliary_launches_excluded':model['auxiliary_stages'],'unexpanded_scope':'lane allocation/rasterization, final instructions, predication/CSE and communication implementation use fixed registry policies; source stages are not replaced by whole unknown function'}
