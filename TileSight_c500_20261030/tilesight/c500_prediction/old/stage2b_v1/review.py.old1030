"""Independent AST denotation/counts and candidate CPU dataflow. No adapter imports."""
import ast,operator,re,math,json
from collections import Counter
import numpy as np
from .common import *

SYM_BIN={'Add':'add','Sub':'sub','Mult':'mul','Div':'div','FloorDiv':'floor_div','Mod':'mod','BitAnd':'bit_and','BitOr':'bit_or','BitXor':'bit_xor','Pow':'pow'}
PRED={'Gt':'ordered_gt','Lt':'ordered_lt','GtE':'ordered_ge','LtE':'ordered_le','Eq':'eq','NotEq':'ne'}

def quant(x,d):
 if d=='bf16':
  u=np.asarray(x,dtype=np.float32).view(np.uint32);z=((u+np.uint32(32767)+((u>>np.uint32(16))&np.uint32(1)))>>np.uint32(16)).astype(np.uint16);return (z.astype(np.uint32)<<np.uint32(16)).view(np.float32)
 return np.asarray(x,dtype={'fp16':np.float16,'fp32':np.float32,'fp64':np.float64,'bool':bool,'int8':np.int8,'uint8':np.uint8,'int32':np.int32,'int64':np.int64}[d])

def apply(f,a,d,attrs):
 if f=='convert':v=a[0]
 elif f in ('add','sub','mul','div','floor_div','mod','pow','bit_and','bit_or','bit_xor'):
  v={'add':operator.add,'sub':operator.sub,'mul':operator.mul,'div':operator.truediv,'floor_div':operator.floordiv,'mod':np.fmod,'pow':np.power,'bit_and':operator.and_,'bit_or':operator.or_,'bit_xor':operator.xor}[f](*a)
 elif f=='compare':v={'ordered_gt':np.greater,'ordered_lt':np.less,'ordered_ge':np.greater_equal,'ordered_le':np.less_equal,'eq':np.equal,'ne':np.not_equal}[attrs['predicate']](*a)
 elif f=='select':v=np.where(*a)
 elif f in ('logical_and','logical_or'):v=(np.logical_and if f=='logical_and' else np.logical_or).reduce(np.broadcast_arrays(*a))
 elif f in ('neg','identity','logical_not','bit_not'):v={'neg':np.negative,'identity':lambda x:x,'logical_not':np.logical_not,'bit_not':np.invert}[f](*a)
 elif f=='rsqrt':v=1/np.sqrt(a[0])
 elif f=='extern':
  intr=attrs['intrinsic'];mapping={'__fdividef':lambda x,y:x/y,'fmodf':np.fmod,'powf':np.power,'copysignf':np.copysign,'__powf':np.power}
  if intr not in mapping:raise ValueError('CPU extern not implemented '+intr)
  v=mapping[intr](*a)
 else:
  funcs={'exp':np.exp,'exp2':np.exp2,'log':np.log,'log2':np.log2,'sqrt':np.sqrt,'sin':np.sin,'cos':np.cos,'tanh':np.tanh,'floor':np.floor,'ceil':np.ceil,'round':np.rint,'trunc':np.trunc,'fabs':np.abs,'isnan':np.isnan,'isinf':np.isinf,'min':np.minimum,'max':np.maximum}
  if f=='erf':
   from scipy.special import erf
   v=erf(*a)
  elif f in funcs:v=funcs[f](*a)
  else:raise ValueError('CPU primitive unsupported '+f)
 return quant(v,d)

def independent_source(base,s):
 # Reparse original TIR, independently bind the actual store and scalar SSA assignments.
 tree=ast.parse((base/'evidence/compilation/jit_00/tir.py').read_text());st=next(n for n in ast.walk(tree) if isinstance(n,(ast.Assign,ast.AnnAssign)) and isinstance(n.targets[0] if isinstance(n,ast.Assign) else n.target,ast.Subscript));assign={n.target.id:n.value for n in ast.walk(tree) if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name)};cache={};counts=Counter();sites=[]
 def primitive(f,a,d,n,attr=None):
  attrs=attr or {};counts[(f,d)]+=s['tile'];term=(f,d,tuple(a),tuple(sorted(attrs.items())));sites.append({'op':f,'dtype':d,'line':n.lineno,'column':n.col_offset,'expression':expr(n),'source_count_per_CTA':s['tile']});return term,d
 def walk(n):
  if isinstance(n,ast.Constant):
   d='bool' if isinstance(n.value,bool) else 'int32' if isinstance(n.value,int) else 'fp32';return ('literal',d,n.value),d
  if isinstance(n,ast.Subscript):
   name=fn(n.value);return ('input',s['input_dtypes'][name],name),s['input_dtypes'][name]
  if isinstance(n,ast.Name):
   if n.id not in cache:cache[n.id]=walk(assign[n.id])
   return cache[n.id]
  if isinstance(n,ast.BinOp):
   left,ld=walk(n.left);right,rd=walk(n.right);kind=SYM_BIN[type(n.op).__name__];typ=ld if ld==rd else 'fp32' if 'fp32' in (ld,rd) else ld
   if typ=='bf16':
    left,_=primitive('convert',[left],'fp32',n);right,_=primitive('convert',[right],'fp32',n);a,_=primitive(kind,[left,right],'fp32',n);return primitive('convert',[a],'bf16',n)
   return primitive(kind,[left,right],typ,n)
  if isinstance(n,ast.Compare):
   left,ld=walk(n.left);right,rd=walk(n.comparators[0]);return primitive('compare',[left,right],'bool',n,{'predicate':PRED[type(n.ops[0]).__name__]})
  if isinstance(n,ast.UnaryOp):
   a,d=walk(n.operand);f={'USub':'neg','UAdd':'identity','Not':'logical_not','Invert':'bit_not'}[type(n.op).__name__];return primitive(f,[a],'bool' if f=='logical_not' else d,n)
  if isinstance(n,ast.BoolOp):return primitive('logical_and' if isinstance(n.op,ast.And) else 'logical_or',[walk(x)[0] for x in n.values],'bool',n)
  if isinstance(n,ast.Call):
   name=fn(n.func)
   if name=='Cast':
    d=dt(literal(n.args[0]));a,ad=walk(n.args[1]);return primitive('convert',[a],d,n) if ad!=d else (a,d)
   if name in ('float16','bfloat16','float32','float64','int8','int32','int64','uint8','bool'):
    d=dt(name);value=literal(n.args[0])
    if value is not None:return ('literal',d,value),d
    a,ad=walk(n.args[0]);return primitive('convert',[a],d,n) if ad!=d else (a,d)
   if name=='call_extern':return primitive('extern',[walk(x)[0] for x in n.args[2:]],dt(literal(n.args[0])),n,{'intrinsic':literal(n.args[1])})
   a=[walk(x) for x in n.args];f={'if_then_else':'select','__log':'log','abs':'fabs','nearbyint':'round','bitwise_and':'bit_and','bitwise_or':'bit_or','bitwise_xor':'bit_xor'}.get(name,name);d='bool' if f in ('isnan','isinf') else a[1][1] if f=='select' else a[0][1];return primitive(f,[x[0] for x in a],d,n)
  raise ValueError('independent source unsupported '+type(n).__name__)
 term,d=walk(st.value)
 if d!=s['output_dtype']:term,d=primitive('convert',[term],s['output_dtype'],st.value)
 return term,counts,sites

def audit(base,s,snapshot,g):
 expected,counts,sites=independent_source(base,s);launch=snapshot['launches'][0];assert launch['threads']==s['threads'];assert launch['work_axes']==[{'name':'bx','extent':s['grid']}];state={};actualcounts=Counter();all_compute=set();used=set();memo={};node_map=[];store=None
 ops=operations(snapshot)
 for buffer in launch['buffers']:assert buffer['shape']==[s['tile']],'wrong fragment tile'
 for op in ops:
  if op['type']=='Load':
   assert op['access']['tile_shape']==[s['tile']] and op['access']['tensor_shape']==[s['N']];assert op['access']['index_map']=={'kind':'projection','work_axes':['bx']};physical=op['access']['tensor'];alias=next(k for k,v in s['input_aliases'].items() if v==physical);assert op['metadata']['tensor_dtype']==s['input_dtypes'][alias],'wrong input storage dtype';assert next(b for b in launch['buffers'] if b['name']==op['writes'][0])['dtype']==s['input_dtypes'][alias];state[op['writes'][0]]=('input',s['input_dtypes'][alias],alias)
  elif op['type']=='Compute':
   spec=op['spec'];attrs=dict(spec['attrs']);attrs['arguments']=json.loads(attrs['arguments_json']);attrs['execution_attrs']=json.loads(attrs['execution_json']);args=[]
   for a in attrs['arguments']:
    if isinstance(a,dict) and 'literal' in a:args.append(('literal',a['dtype'],a['literal']))
    else:
     key=a['input'] if isinstance(a,dict) else a
     if key not in state:raise ValueError('unknown candidate dependency '+str(key))
     args.append(state[key]);used.add(key)
   # Read contract must agree with executable dataflow attrs, not just names in attrs.
   wantreads=[a['input'] if isinstance(a,dict) else a for a in attrs['arguments'] if not(isinstance(a,dict) and 'literal' in a)]
   assert sorted(set(op['reads']))==sorted(set(wantreads)),'candidate read edges disagree'
   f=attrs['primitive'];d=spec['result'].get('storage_dtype',spec['result'].get('dtype'));meta=attrs['execution_attrs'];meaning={k:meta[k] for k in ('predicate','intrinsic') if k in meta};term=(f,d,tuple(args),tuple(sorted(meaning.items())));name=spec['result']['name'];state[name]=term;all_compute.add(name);assert next(b for b in launch['buffers'] if b['name']==name)['dtype']==d,'fragment/result dtype mismatch'
   work=spec['operations'];assert len(work)==1
   w=work[0];assert w['op_class']==f and w['count']==s['tile'],'source dynamic work mismatch'
   expected_engine='sfu' if f in ('exp','exp2','log','log2','sqrt','rsqrt','sin','cos','tanh','erf','pow') else 'cuda';assert w['engine']==expected_engine
   expected_work_dtype='fp32' if f=='convert' else meta.get('comparison_dtype',d);assert w['dtype']==expected_work_dtype,'wrong pricing dtype'
   assert w['attrs']['issue_unit']==('sfu_op' if expected_engine=='sfu' else 'cuda_instruction'),'wrong work unit'
   actualcounts[(f,d)]+=w['count'];node_map.append({'Program_node':op['op_id'],'primitive':f,'execution_dtype':d,'dependencies':wantreads,'source_line':attrs['source_line'],'source_column':attrs['source_column'],'matching_TIR_subexpressions':[x for x in sites if x['op']==f and x['dtype']==d and x['line']==attrs['source_line'] and x['column']==attrs['source_column']],'SSA_candidates':[{'id':n['id'],'line':n['line'],'file':n['file'],'sha256':n['sha256'],'input_handles':n['input_handles']} for fun in g['IR']['functions'] for n in fun['nodes'] if IR_match(f,n['text']) and n['input_handles']==term_handles(term,s)],'SSA_mapping_scope':'candidate operation sites only; not one-to-one or normalized count certification'})
  elif op['type']=='Store':store=state[op['reads'][0]];used.add(op['reads'][0])
  else:raise ValueError('unexpected op in flat Program')
 assert store==expected,'candidate operation/constant/dtype/dependency differs from independent source'
 assert counts==actualcounts,'independent source dynamic aggregates differ'
 assert all_compute<=used,'unused charged compute'
 from tilesight import program_from_snapshot,program_to_snapshot
 assert program_to_snapshot(program_from_snapshot(snapshot))==snapshot,'snapshot roundtrip'
 return {'status':'PASS_TIR_Program_dataflow_and_source_domain_counts','Program_semantics':'PASS_independent_symbolic','dynamic_work':'PASS_source-expression-v1_only','LLVM_normalized_work':'NOT_CERTIFIED_requires_def_use_CSE_FMA_and_shared_constant_mapping','physical_instruction_cost':'NOT_VERIFIED','source_counts':{'%s.%s'%k:v for k,v in sorted(counts.items())},'node_mapping':node_map,'independent_path':'original TIR recursive denotation vs snapshot executable dependencies; no plan/construct/build_dag calls','proof_scope':'core expression semantics; wrapper binding, LLVM normalization and costs are separate'}

def term_handles(term,s):
 ans=set()
 def visit(t):
  if t[0]=='input':ans.add('%'+s['input_aliases'][t[2]]+'.coerce')
  elif t[0]!='literal':
   for x in t[2]:visit(x)
 visit(term);return sorted(ans)

def IR_match(op,text):
 patterns={'add':r'^fadd |@llvm\.fma','sub':r'^fsub |@llvm\.fma','mul':r'^fmul |@llvm\.fma','convert':r'(convert\.|cvt\.|fpext |fptrunc |f32tobf16|32767|to float)','compare':r'^fcmp |^icmp ','select':r'^select ','min':r'(min|fcmp |select )','max':r'(max|fcmp |select )','neg':r'^fneg |^fsub ','fabs':r'(fabs|and i)','extern':r'call '}
 return bool(re.search(patterns.get(op,r'@llvm\.'+op+r'\b'),text))

def program_execute(snapshot,inputs):
 state={};out=None
 for op in operations(snapshot):
  if op['type']=='Load':state[op['writes'][0]]=inputs[op['access']['tensor']]
  elif op['type']=='Compute':
   s=op['spec'];a=dict(s['attrs']);a['arguments']=json.loads(a['arguments_json']);a['execution_attrs']=json.loads(a['execution_json']);values=[]
   for x in a['arguments']:
    if isinstance(x,dict) and 'literal' in x:values.append(quant(x['literal'],x['dtype']))
    else:values.append(state[x['input'] if isinstance(x,dict) else x])
   state[s['result']['name']]=apply(a['primitive'],values,s['result'].get('storage_dtype',s['result'].get('dtype')),a['execution_attrs'])
  elif op['type']=='Store':out=state[op['reads'][0]]
 assert out is not None;return out

def term_execute(t,inputs):
 if t[0]=='literal':return quant(t[2],t[1])
 if t[0]=='input':return inputs[t[2]]
 return apply(t[0],[term_execute(x,inputs) for x in t[2]],t[1],dict(t[3]))

def numeric(base,s,snapshot):
 rng=np.random.default_rng(20261030);physical={p:quant(rng.uniform(.25,1.2,s['tile']),s['input_dtypes'][k]) for k,p in s['input_aliases'].items()};logical={k:physical[p] for k,p in s['input_aliases'].items()};term,_,_=independent_source(base,s)
 with np.errstate(all='ignore'):
  got=program_execute(snapshot,physical);ref=term_execute(term,logical)
 np.testing.assert_equal(got,ref)
 return {'status':'PASS_Program_vs_independent_TIR_denotation','elements':s['tile'],'domain':'one complete logical CTA with seeded bounded CPU inputs; exact address proof covers remaining CTA','scope':'NumPy expression/conversion checks, NOT device intrinsic bit-exactness; independent external mathematical reference not supplied for composite approximations','separate_reference':'NOT_RUN_independent_highlevel_operator_reference','input_generation':'CPU only, no frozen target tensor/time loaded'}

def ordered_direction_check(text,predicate='ordered_gt'):
 # R1 accepted directions: ogt data, +0; equivalent olt +0, data. Reversed rejected.
 if predicate=='ordered_gt':
  return bool(re.search(r'fcmp ogt (?:half|float) %[\w.$-]+, (?:0xH0000|0\.000000e\+00)',text) or re.search(r'fcmp olt (?:half|float) (?:0xH0000|0\.000000e\+00), %[\w.$-]+',text))
 raise ValueError('unsupported direction proof')

def binary_reference(base,s,snapshot,operation):
 rng=np.random.default_rng(1823);physical={p:quant(rng.uniform(-2,2,s['tile']),s['input_dtypes'][k]) for k,p in s['input_aliases'].items()};a=physical['a'];b=physical['b'];values=[]
 for x,y in zip(a,b):
  z=float(x)-float(y) if operation=='sub' else float(x)*float(y)
  values.append(float(np.float32(z)) if s['output_dtype']=='bf16' else z)
 expected=quant(values,s['output_dtype']);got=program_execute(snapshot,physical);np.testing.assert_equal(got,expected)
 return {'status':'PASS_Program_vs_separate_scalar_binary_reference','elements':s['tile'],'reference':'Python scalar arithmetic per original quantized input, explicit FP32 round then storage round for BF16','device_bit_exactness':False,'covers':'bounded finite values; symbolic/SSA checks cover operation and dependency, not hardware FP exception behavior'}

def ordered_positive_zero_clause(e):
 """R1 receipt clause integrated verbatim in meaning; no builder reconstruction."""
 assert e['kind']=='relu'
 for c in e['comparisons']:
  opcode=re.search(r'\b(ogt|olt)\b',c['text'])[1];ids=c['uses'];data=[i for i,u in enumerate(ids) if e['SSA_origins'].get(u)==['x']];assert len(data)==1
  if e['dtype']=='fp16':assert opcode=='ogt' and data[0]==0 and '0xH0000' in c['text']
  else:
   zero=e['zero_sharing']['zero_promote_definition']['id'];assert len(ids)==2
   assert (opcode=='olt' and data[0]==1 and ids[0]==zero) or (opcode=='ogt' and data[0]==0 and ids[1]==zero),'ordered comparison is not x > positive zero'
 return len(e['comparisons'])

def shared_zero_work_clause(snapshot,e):
 """R1 shared constants: target def/use determines dynamic work, not a builder literal."""
 assert e['dtype']=='bf16' and e['kind']=='relu';z=e['zero_sharing'];assert z is not None
 count=len([n for n in e['ssa'] if n['id']==z['zero_definition']['id']])*e['threads'];promote_count=len([n for n in e['ssa'] if n['id']==z['zero_promote_definition']['id']])*e['threads']
 assert len(z['comparison_users'])==len(e['comparisons']) and len(z['selection_users'])==len(e['selects'])
 found={}
 for op in operations(snapshot):
  if op['type']=='Compute':
   for w in op['spec']['operations']:
    role=w['attrs'].get('native_role')
    if role in ('zero_bf16_per_thread','zero_promote_per_thread'):found[role]=w['count']
 assert found=={'zero_bf16_per_thread':count,'zero_promote_per_thread':promote_count},'shared scalar constant overcount/undercount'
 return count
