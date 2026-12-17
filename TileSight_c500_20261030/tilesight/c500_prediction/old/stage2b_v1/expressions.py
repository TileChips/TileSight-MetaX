"""Typed source-expression adapter. Source work is deliberately separate from LLVM work."""
import ast,math,operator,re,json
from .common import *

BIN={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'div',ast.FloorDiv:'floor_div',ast.Mod:'mod',ast.BitAnd:'bit_and',ast.BitOr:'bit_or',ast.BitXor:'bit_xor',ast.Pow:'pow'}
CMP={ast.Gt:'ordered_gt',ast.Lt:'ordered_lt',ast.GtE:'ordered_ge',ast.LtE:'ordered_le',ast.Eq:'eq',ast.NotEq:'ne'}
MATH={'exp','exp2','log','log2','__log','sqrt','rsqrt','sin','cos','tanh','erf','floor','ceil','round','trunc','fabs','abs','min','max','isnan','isinf','if_then_else','pow','nearbyint','bitwise_and','bitwise_or','bitwise_xor'}

def straight_input(base,g):
 source_text=(base/'evidence/compilation/jit_00/tir.py').read_text();tree=ast.parse(source_text);assert all(x['matches'] for x in g['launch_crosscheck']),'resource/TIR launch conflict';buf=g['buffers'];copies=[];stores=[];temps={};parallel=[x for x in g['loops'] if x['kind']=='parallel'];other=[x for x in g['loops'] if x['kind'] not in ('thread_binding','parallel')]
 if other:raise PendingAdapter('loop-carried/stateful expression adapter required: '+','.join(x['variable'] for x in other))
 if len(parallel) not in (1,2):raise PendingAdapter('non-flat/multiple logical loop domains need adapter')
 tile=math.prod(x['extent_if_constant'] for x in parallel if isinstance(x['extent_if_constant'],int))
 for n in ast.walk(tree):
  if isinstance(n,ast.Call) and fn(n.func)=='copy':copies.append(n)
  if isinstance(n,(ast.Assign,ast.AnnAssign)):
   t=n.targets[0] if isinstance(n,ast.Assign) else n.target
   if isinstance(t,ast.Subscript):stores.append(n)
   elif isinstance(n,ast.AnnAssign) and isinstance(t,ast.Name):temps[t.id]=n.value
 if len(stores)!=1:raise PendingAdapter('multiple stores need multi-output/state adapter')
 st=stores[0];target=st.targets[0] if isinstance(st,ast.Assign) else st.target;out=fn(target.value);globalout=out
 aliases={};loads={};outputcopy=None
 for c in copies:
  if not all(isinstance(x,ast.Call) and fn(x.func)=='region' for x in c.args):raise PendingAdapter('non-region copy adapter needed')
  l,r=c.args;ls,rs=l.args[0],r.args[0];a,b=fn(ls.value),fn(rs.value)
  if a in buf and buf[a]['kind']=='match_buffer':loads[b]=a;aliases[b]=a
  if b in buf and buf[b]['kind']=='match_buffer':
   if a!=out:raise PendingAdapter('multiple copy stages')
   globalout=b;outputcopy=c
 inputs=sorted({fn(n.value) for n in ast.walk(st.value) if isinstance(n,ast.Subscript)}|{fn(n.value) for v in temps.values() for n in ast.walk(v) if isinstance(n,ast.Subscript)})
 inputs=[x for x in inputs if x in buf and x!=out]
 for name in inputs:
  if name not in aliases:
   if buf[name]['kind']=='match_buffer':aliases[name]=name;loads[name]=name
   else:raise PendingAdapter('unbound temporary read '+name)
 if not inputs:raise PendingAdapter('no live physical input')
 outputshape=buf[globalout]['shape'];N=math.prod(outputshape);grid=g['resources']['grid_x'];threads=g['resources']['threads']
 if g['resources'].get('grid_y',1)!=1 or g['resources'].get('grid_z',1)!=1:raise PendingAdapter('multi-dimensional CTA adapter required')
 if tile*grid!=N:raise AddressCondition('tail/mask or non-flat output map requires conditional address adapter')
 # Require literal contiguous region maps for register-copy; explicit maps are checked by an independent enumerator.
 for name in inputs:
  physical=aliases[name]
  if math.prod(buf[physical]['shape'])!=N:raise AddressCondition('actual physical '+physical+' differs from output domain; needs identity-preserving broadcast/gated/gather map')
 if any(buf[x]['kind']=='match_buffer' for x in inputs):raise AddressCondition('explicit_parallel index map requires exact per-thread address adapter')
 for c in copies:
  l,r=c.args;src,dst=l.args[0],r.args[0]
  glob=src if fn(src.value) in {aliases[n] for n in inputs} else dst
  if fn(glob.value) in buf and buf[fn(glob.value)]['kind']=='match_buffer':
   if expr(glob.slice) not in ('bx * '+str(tile),str(tile)+' * bx'):raise AddressCondition('non-contiguous region '+expr(glob))
 # Verify local index coverage with safely evaluated integer AST at boundary CTA, not Python eval.
 def idx(n,e):
  if isinstance(n,ast.Constant):return n.value
  if isinstance(n,ast.Name):
   if n.id in e:return e[n.id]
   if n.id in temps:return idx(temps[n.id],e)
  if isinstance(n,ast.BinOp):return {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}[type(n.op)](idx(n.left,e),idx(n.right,e))
  raise AddressCondition('unsupported local address expression '+expr(n))
 import itertools
 domains=[range(x['extent_if_constant']) for x in parallel];coordinates=list(itertools.product(*domains));expected=list(range(tile))
 for n in [target]+[n for n in ast.walk(st.value) if isinstance(n,ast.Subscript)]+[n for v in temps.values() for n in ast.walk(v) if isinstance(n,ast.Subscript)]:
  got=[idx(n.slice,dict(zip([x['variable'] for x in parallel],v))) for v in coordinates]
  if got!=expected:raise AddressCondition('local index is not bijective contiguous lane map: '+expr(n))
 return {'case':read(base/'case_identity.json')['case'] if (base/'case_identity.json').exists() else base.parts[-3],'N':N,'tile':tile,'threads':threads,'grid':grid,'input_aliases':{k:aliases[k] for k in inputs},'input_dtypes':{k:dt(buf[k]['dtype']) for k in inputs},'output_buffer':globalout,'output_dtype':dt(buf[globalout]['dtype']),'store_buffer':out,'store_expr':ast.get_source_segment(source_text,st.value),'store_line':st.value.lineno,'store_column':st.value.col_offset,'temps':{k:ast.get_source_segment(source_text,v) for k,v in temps.items()},'temp_locations':{k:{'line':v.lineno,'column':v.col_offset} for k,v in temps.items()},'address_audit':{'status':'PASS_enumerated_each_local_element','local_elements':tile,'CTA_identity':'flat physical address bx*tile+lane for actual global tensor','CTA_boundaries':[0,grid-1],'covered_range':[0,N-1],'tail':0,'thread_binding_extra_multiplier':False,'cross_CTA_disjoint':True},'precision_scope':'TIR explicit typing; implicit BF16 arithmetic expanded only when actual compile input/IR contain conversions; IR CSE/FMA normalization separately pending'}

def build_dag(s):
 nodes=[];env={};counter=0
 def parse_at(text,line,column):
  root=ast.parse(text,mode='eval').body
  for x in ast.walk(root):
   if hasattr(x,'lineno'):
    if x.lineno==1:x.col_offset+=column;x.end_col_offset+=column if x.end_lineno==1 else 0
    x.lineno+=line-1;x.end_lineno+=line-1
  return root
 def emit(op,args,d,n,attrs=None):
  nonlocal counter
  ident='v'+str(counter);counter+=1
  node={'id':ident,'op':op,'inputs':args,'dtype':d,'attrs':attrs or {},'line':getattr(n,'lineno',s['store_line']),'column':getattr(n,'col_offset',0),'expression':expr(n),'source_count_per_CTA':s['tile']};nodes.append(node);return ident,d
 def rec(n):
  if isinstance(n,ast.Constant):return {'literal':n.value,'dtype':'bool' if isinstance(n.value,bool) else 'int32' if isinstance(n.value,int) else 'fp32'},'bool' if isinstance(n.value,bool) else 'int32' if isinstance(n.value,int) else 'fp32'
  if isinstance(n,ast.Name):
   if n.id in env:return env[n.id]
   if n.id in s['temps']:
    ans=rec(parse_at(s['temps'][n.id],s['temp_locations'][n.id]['line'],s['temp_locations'][n.id]['column']));env[n.id]=ans;return ans
   raise PendingAdapter('unresolved scalar '+n.id)
  if isinstance(n,ast.Subscript):
   k=fn(n.value)
   if k not in s['input_aliases']:raise PendingAdapter('unbound scalar buffer '+k)
   return {'input':k},s['input_dtypes'][k]
  if isinstance(n,ast.BinOp):
   if type(n.op) not in BIN:raise PendingAdapter('binary '+type(n.op).__name__)
   a,da=rec(n.left);b,db=rec(n.right);d=da if da==db else 'fp32' if 'fp32' in (da,db) else da
   if d=='bf16':
    a,_=emit('convert',[a],'fp32',n,{'implicit_BF16_widen':True});b,_=emit('convert',[b],'fp32',n,{'implicit_BF16_widen':True});v,_=emit(BIN[type(n.op)],[a,b],'fp32',n);return emit('convert',[v],'bf16',n,{'implicit_BF16_RNE':True})
   return emit(BIN[type(n.op)],[a,b],d,n)
  if isinstance(n,ast.UnaryOp):
   a,d=rec(n.operand);op={ast.USub:'neg',ast.UAdd:'identity',ast.Not:'logical_not',ast.Invert:'bit_not'}.get(type(n.op))
   if op is None:raise PendingAdapter('unary')
   return emit(op,[a],'bool' if op=='logical_not' else d,n)
  if isinstance(n,ast.Compare):
   if len(n.ops)!=1:raise PendingAdapter('chained comparison')
   a,da=rec(n.left);b,db=rec(n.comparators[0]);return emit('compare',[a,b],'bool',n,{'predicate':CMP[type(n.ops[0])],'comparison_dtype':da})
  if isinstance(n,ast.BoolOp):
   aa=[rec(x)[0] for x in n.values];return emit('logical_and' if isinstance(n.op,ast.And) else 'logical_or',aa,'bool',n)
  if isinstance(n,ast.Call):
   f=fn(n.func)
   if f in ('Cast','cast'):
    d=dt(literal(n.args[0]));a,da=rec(n.args[1]);return emit('convert',[a],d,n,{'from_dtype':da,'explicit':True}) if d!=da else (a,d)
   if f in ('float16','bfloat16','float32','float64','int8','int32','int64','uint8','bool'):
    d=dt(f);v=literal(n.args[0])
    if v is not None:return {'literal':v,'dtype':d},d
    a,da=rec(n.args[0]);return emit('convert',[a],d,n,{'from_dtype':da,'typed_constructor':True}) if da!=d else (a,d)
   if f=='call_extern':
    d=dt(literal(n.args[0]));intrinsic=literal(n.args[1]);aa=[rec(x)[0] for x in n.args[2:]]
    return emit('extern',[*aa],d,n,{'intrinsic':intrinsic,'macro_cost_unresolved':True})
   if f not in MATH:raise PendingAdapter('source helper expansion required: '+f)
   args=[rec(x) for x in n.args];d=args[1][1] if f=='if_then_else' else args[0][1]
   if f in ('isnan','isinf'):d='bool'
   return emit({'if_then_else':'select','__log':'log','abs':'fabs','nearbyint':'round','bitwise_and':'bit_and','bitwise_or':'bit_or','bitwise_xor':'bit_xor'}.get(f,f),[x[0] for x in args],d,n)
  raise PendingAdapter('expression '+type(n).__name__)
 result,d=rec(parse_at(s['store_expr'],s['store_line'],s['store_column']))
 if d!=s['output_dtype']:result,d=emit('convert',[result],s['output_dtype'],parse_at(s['store_expr'],s['store_line'],s['store_column']),{'implicit_store_conversion':True,'from_dtype':d})
 return {'nodes':nodes,'output':result,'output_dtype':d,'policy':'source-expression-v1, explicit logical evaluations; not CSE/ISA normalization'}

def construct(s,dag):
 from tilesight import KernelBuilder
 from tilesight.modeling.ops.schema import ScalarWorkSpec,ElementwiseOpSpec,TensorOperandSpec,TensorResultSpec
 kb=KernelBuilder('native_elementwise',grid={'bx':s['grid']},threads=s['threads'],residency='auto',metadata={'source_count_policy':'source-expression-v1','native_launch_preserved':True,'formal_prediction_allowed':False});buffers={};ops=[]
 for name,physical in s['input_aliases'].items():
  ten=kb.tensor(physical,(s['N'],),s['input_dtypes'][name]);reg=kb.fragment(name,(s['tile'],),s['input_dtypes'][name]);ops.append(kb.copy(ten['bx'],reg,name='load_'+name,engine='ldst'));buffers[name]=reg
 for n in dag['nodes']:
  ins=[buffers[a['input'] if isinstance(a,dict) else a] for a in n['inputs'] if not(isinstance(a,dict) and 'literal' in a)];out=kb.fragment(n['id'],(s['tile'],),n['dtype']);f=n['op'];engine='sfu' if f in ('exp','exp2','log','log2','sqrt','rsqrt','sin','cos','tanh','erf','pow') else 'cuda';workdtype='fp32' if f=='convert' else n['attrs'].get('comparison_dtype',n['dtype']);flops=1 if f in ('add','sub','mul') else 0
  # Execution and pricing are explicitly distinct; unvalidated requests remain blocked regardless of lookup.
  w=ScalarWorkSpec(f,s['tile'],engine,workdtype,flops,1.0,attrs={'issue_unit':'sfu_op' if engine=='sfu' else 'cuda_instruction','policy':'source-expression-v1','pricing_mapping':'unvalidated' if f not in ('add','sub','mul','convert','exp','log','sqrt') else 'native_baseline_candidate'})
  spec=ElementwiseOpSpec(n['id'],tuple(TensorOperandSpec(b.name,b.shape,b.dtype) for b in ins) or (TensorOperandSpec(out.name,out.shape,out.dtype),),TensorResultSpec(out.name,out.shape,out.dtype),(w,),compute_dtype=n['dtype'],attrs={'primitive':f,'arguments_json':json.dumps(n['inputs'],sort_keys=True),'execution_json':json.dumps(n['attrs'],sort_keys=True),'source_line':n['line'],'source_column':n['column']})
  ops.append(kb.compute(n['id'],spec,reads=ins,writes=[out]));buffers[n['id']]=out
 outid=dag['output'];outid=outid['input'] if isinstance(outid,dict) and 'input' in outid else outid
 if not isinstance(outid,str):raise PendingAdapter('constant-only output adapter')
 ten=kb.tensor(s['output_buffer'],(s['N'],),s['output_dtype']);ops.append(kb.copy(buffers[outid],ten['bx'],name='store_output',engine='ldst'));return kb.program(name='candidate_source_expression'),ops
