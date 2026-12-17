"""Independent TIR/target-kernel SSA extractor. No builder/plan imports."""
import ast,re,math
from collections import Counter
from .common import sha,read

def loc(base,p,line,value,method):return {'source':str(p.relative_to(base)),'line':line,'sha256':sha(p),'value':value,'method':method}
def name(n):return n.attr if isinstance(n,ast.Attribute) else n.id if isinstance(n,ast.Name) else ''
def extract(base):
 tir=base/'evidence/compilation/jit_00/tir.py';ir=base/'ir/compile_00/kernel.ll';code=base/'evidence/compilation/compile_00/compile_input.maca';tree=ast.parse(tir.read_text());parents={c:n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
 buffers={};binding={};parallel=[];store=None
 for n in ast.walk(tree):
  if isinstance(n,ast.For) and isinstance(n.iter,ast.Call):
   if name(n.iter.func)=='thread_binding':binding[next(ast.literal_eval(k.value) for k in n.iter.keywords if k.arg=='thread')]=ast.literal_eval(n.iter.args[0])
   if name(n.iter.func)=='parallel':parallel.append((n.target.id,ast.literal_eval(n.iter.args[0]),n.lineno))
  if isinstance(n,(ast.Assign,ast.AnnAssign)):
   target=n.targets[0] if isinstance(n,ast.Assign) else n.target
   if isinstance(n.value,ast.Call) and name(n.value.func) in ['match_buffer','sblock_alloc_buffer','alloc_buffer']:
    match=name(n.value.func)=='match_buffer';args=n.value.args;buffers[ast.unparse(target)]={'shape':list(ast.literal_eval(args[1 if match else 0])),'dtype':ast.literal_eval(args[2 if match else 1]),'global':match,'line':n.lineno}
   elif isinstance(target,ast.Subscript):
    if store is not None:raise ValueError('Multiple stores require new independent frontend')
    store=n
 assert store is not None and len(parallel)==2
 target=store.targets[0] if isinstance(store,ast.Assign) else store.target;rhs=store.value
 d=buffers[name(target.value)]['dtype'];dtype='fp16' if d=='float16' else 'bf16';N=math.prod(next(v['shape'] for k,v in buffers.items() if k=='y'));th=binding['threadIdx.x'];grid=binding['blockIdx.x'];tile=math.prod(x[1] for x in parallel)
 assert th==parallel[0][1] and tile==N//grid and N%tile==0
 assert binding.get('threadIdx.y',1)==binding.get('threadIdx.z',1)==1
 context=[];cur=store
 while cur in parents:
  cur=parents[cur]
  if isinstance(cur,ast.For):context.append(loc(base,tir,cur.lineno,ast.unparse(cur.iter),'AST_loop_domain'))
 if isinstance(rhs,ast.BinOp):
  assert isinstance(rhs.op,ast.Add),'unsupported arithmetic source';kind='add'
 elif isinstance(rhs,ast.Call) and name(rhs.func)=='if_then_else':
  assert isinstance(rhs.args[0],ast.Compare) and isinstance(rhs.args[0].ops[0],ast.Gt);kind='relu'
  assert isinstance(rhs.args[1],ast.Subscript),'ReLU must select original load';assert isinstance(rhs.args[2],ast.Call) and ast.literal_eval(rhs.args[2].args[0])==0
 else:
  assert isinstance(rhs,ast.Call) and name(rhs.func)=='Cast';inner=rhs.args[1];kind={'sqrt':'sqrt','exp':'exp','__log':'log'}[name(inner.func)]
  assert name(inner.args[0].func)=='Cast' and ast.literal_eval(inner.args[0].args[0])=='float32'
 # Only the compiled target entry, matched to generated definition; never entire module.
 symbol=re.search(r'__launch_bounds__\([^)]*\)\s+(\w+)\(',code.read_text())[1]
 lines=ir.read_text().splitlines();start=next(i for i,l in enumerate(lines) if re.match(r'^define.*metaxgpu_kernel.*@'+re.escape(symbol)+r'\(',l));end=next(i for i in range(start+1,len(lines)) if lines[i]=='}');body=lines[start+1:end]
 if any(re.search(r'^\s*(br |switch |.*\bphi )',l) for l in body):raise ValueError('Dynamic CFG requires independent path-domain accounting')
 nodes={};stores=[]
 for i,line in enumerate(body,start+2):
  m=re.match(r'\s*(%[\w.$-]+) = (.*)',line)
  if m:
   ident,text=m.groups();uses=re.findall(r'%[\w.$-]+',text.split(', !dbg')[0]);nodes[ident]={'id':ident,'text':text,'uses':uses,'source':str(ir.relative_to(base)),'line':i,'sha256':sha(ir),'method':'target_function_SSA_parse'}
  elif re.match(r'\s*store ',line):stores.append({**loc(base,ir,i,line.strip(),'target_store_SSA'),'id':'store@'+str(i),'uses':re.findall(r'%[\w.$-]+',line.split(', !dbg')[0])})
 assert stores,'no output store in target'
 def ancestors(ident,seen=None):
  seen=set() if seen is None else seen
  if ident in seen:return seen
  seen.add(ident)
  if ident in nodes:
   for u in nodes[ident]['uses']:ancestors(u,seen)
  return seen
 def origins(ident):
  ans=set()
  for u in ancestors(ident):
   if u in nodes and nodes[u]['text'].startswith('load '):
    for z in ancestors(u):
     m=re.fullmatch(r'%(a|b|x)\.coerce',z)
     if m:ans.add(m[1])
  return sorted(ans)
 live=set()
 for st in stores:
  for u in re.findall(r'%[\w.$-]+',st['value']):live|=ancestors(u)
 data_nodes=[v for k,v in nodes.items() if k in live]
 select=[v for v in data_nodes if v['text'].startswith('select i1 ')];cmp=[v for v in data_nodes if v['text'].startswith('fcmp ')];adds=[v for v in data_nodes if v['text'].startswith('fadd ')];mathroots=[v for v in data_nodes if re.search(r'@llvm\.(sqrt|exp2|log)\.f32\(',v['text'])]
 native_lanes=[]
 for v in adds:
  m=re.search(r'<(\d+) x half>',v['text']);native_lanes.append(int(m[1]) if m else 1)
 if kind=='add':assert sum(native_lanes)*th==tile and all(origins(v['id'])==['a','b'] for v in adds),'target add data/count mismatch'
 if kind in ['sqrt','exp','log']:
  assert len(mathroots)*th==tile and all(origins(v['id'])==['x'] for v in mathroots),'target math path/domain mismatch'
  assert all('@llvm.'+{'sqrt':'sqrt','exp':'exp2','log':'log'}[kind]+'.f32(' in v['text'] for v in mathroots)
  if kind=='log':assert '__logf(' in code.read_text()
 def is_input_promote(v):
  t=v['text'];anc=[nodes[x]['text'] for x in ancestors(v['id']) if x in nodes and x!=v['id']]
  return (('convert.from.fp16.f32' in t) or ('bitcast i32 ' in t and ' to float' in t)) and bool(origins(v['id'])) and not any(re.search(r'\bf(?:add|mul|div|sub)\b|@llvm\.(sqrt|exp|log|fma)',a) for a in anc)
 promotes=[v for v in data_nodes if is_input_promote(v)]
 rounders=[v for v in data_nodes if ('convert.to.fp16.f32' in v['text'] or re.search(r'^fptrunc .* to half',v['text']) or ('f32tobf16' in v['text'] and origins(v['id'])) or re.search(r'^add i32 .*32767',v['text']))]
 zero=[];zero_float=[];sharing=None;select_types=[];select_masks=[]
 if kind=='relu':
  assert len(cmp)*th==tile and len(select)==len(cmp)
  precision='half' if dtype=='fp16' else 'float';assert all(re.search(r'\b(?:ogt|olt) '+precision+r' ',v['text']) for v in cmp)
  assert all(origins(v['id'])==['x'] for v in cmp)
  for sel in select:
   typ=re.search(r', (i\d+) ',sel['text'])[1];select_types.append(typ)
   assert sel['uses'][0] in {v['id'] for v in cmp}
   if dtype=='fp16':
    assert typ=='i64' and re.search(r', i64 0(?:,|$)',sel['text'])
    true=nodes[sel['uses'][1]];m=re.search(r'and i64 %[^,]+, (-?\d+)',true['text']);assert m
    mask=int(m[1])%2**64;assert mask.bit_count()==16;select_masks.append(mask)
   else:assert typ=='i16'
  if dtype=='fp16':assert sum(select_masks)==2**64-1 and all(not(a&b) for i,a in enumerate(select_masks) for b in select_masks[i+1:])
  else:
   zero=[v for v in data_nodes if 'cvt.f32tobf16(float 0.000000e+00)' in v['text']];assert len(zero)==1
   zid=zero[0]['id'];zero_float=[v for v in data_nodes if 'bitcast i32 ' in v['text'] and ' to float' in v['text'] and zid in ancestors(v['id'])];assert len(zero_float)==1
   zfloat=zero_float[0]['id'];assert all(zfloat in v['uses'] for v in cmp);assert all(zid in v['uses'] for v in select)
   sharing={'zero_definition':zero[0],'zero_promote_definition':zero_float[0],'comparison_users':[v['id'] for v in cmp],'selection_users':[v['id'] for v in select],'zero_dynamic_per_CTA':len(zero)*th,'zero_promote_dynamic_per_CTA':len(zero_float)*th,'reason':'one live definition in straight-line per-thread entry, shared by all per-lane comparisons/selects; thread extent from TIR, not builder plan'}
 if kind=='add' and dtype=='bf16':
  for tensor in ['a','b']:
   loaded_bits=sum(int(re.search(r'^load i(\d+)',v['text'])[1]) for v in data_nodes if v['text'].startswith('load ') and origins(v['id'])==[tensor])
   assert sum(origins(v['id'])==[tensor] for v in promotes)==loaded_bits//16
  assert len(rounders)==len(adds)
 if kind in ['sqrt','exp','log']:assert len(promotes)*th==len(rounders)*th==tile

 bit_cache={}
 def bit_trace(ident):
  if ident in bit_cache:return bit_cache[ident]
  v=nodes[ident];t=v['text'];u=v['uses'];result=None
  if t.startswith('load i64'):result=list(range(64))
  elif t.startswith(('trunc ','zext ','sext ')):
   bits=int(re.search(r' to i(\d+)',t)[1]);src=bit_trace(u[0]);result=(src+[None]*bits)[:bits]
  elif t.startswith('bitcast '):result=bit_trace(u[0])
  elif t.startswith(('lshr ','shl ')):
   width=int(re.search(r'i(\d+)',t)[1]);amount=int(re.search(r', (\d+)',t)[1]);src=bit_trace(u[0]);result=(src[amount:]+[None]*amount)[:width] if t.startswith('lshr') else ([None]*amount+src)[:width]
  elif t.startswith('and '):
   mask=int(re.search(r', (-?\d+)',t)[1]);src=bit_trace(u[0]);result=[x if (mask>>i)&1 else None for i,x in enumerate(src)]
  else:raise ValueError('unsupported raw-bit data provenance '+t)
  bit_cache[ident]=result;return result
 lane_pairs=[]
 if kind=='relu':
  for sel in select:
   comparison=nodes[sel['uses'][0]];data_args=[x for x in comparison['uses'] if origins(x)==['x']];assert len(data_args)==1
   data_bits=sorted(x for x in bit_trace(data_args[0]) if x is not None);selected_bits=sorted(x for x in bit_trace(sel['uses'][1]) if x is not None)
   assert data_bits==selected_bits and len(data_bits)==16 and data_bits==list(range(data_bits[0],data_bits[0]+16)) and data_bits[0]%16==0,'predicate and raw selected lane differ'
   lane_pairs.append({'comparison':comparison['id'],'select':sel['id'],'input_bit_range':[data_bits[0],data_bits[-1]],'logical_bits':16,'LLVM_type':re.search(r', (i\d+) ',sel['text'])[1]})
 def expression_category(n):
  current=n
  while current in parents:
   parent=parents[current]
   if isinstance(parent,ast.Subscript) and parent.slice is current:return 'index_expression'
   if parent is rhs:break
   current=parent
  return 'data_expression'
 effects=[loc(base,ir,i,l.strip(),'target_control_effect') for i,l in enumerate(body,start+2) if re.match(r'\s*(?:tail )?call void ',l)]
 sites=[{'category':expression_category(n),'expression':ast.unparse(n),'AST_type':type(n).__name__,'source':str(tir.relative_to(base)),'line':n.lineno,'column':n.col_offset,'end_column':n.end_col_offset,'sha256':sha(tir)} for n in ast.walk(rhs) if isinstance(n,(ast.Subscript,ast.Call,ast.Compare,ast.BinOp))]
 return {'target_control_effects':effects,'effect_scope':'Side-effect/control operations retained in source order; normalized math/convert macros do not prove their physical cost or hardware FP environment behavior','expression_sites':sites,'lane_pairs':lane_pairs,'schema':'r1.independent.evidence','kind':kind,'dtype':dtype,'N':N,'threads':th,'tile':tile,'grid':grid,'npt':tile//th,'broadcast':kind=='add' and math.prod(buffers['b']['shape'])!=N,'buffers':buffers,'store':loc(base,tir,store.lineno,{'target':ast.unparse(target),'rhs':ast.unparse(rhs)},'AST_data_expression'),'loops':context,'parallel_domains':parallel,'target':{'symbol':symbol,'start_line':start+1,'end_line':end+1,'source':str(ir.relative_to(base)),'sha256':sha(ir),'straight_line_per_thread':True},'ssa':list(nodes.values()),'stores':stores,'live_ids':sorted(live),'promotes':promotes,'rounders':rounders,'math':adds if kind=='add' else mathroots,'comparisons':cmp,'selects':select,'zero_sharing':sharing,'select_types':sorted(set(select_types)),'select_masks':select_masks,'SSA_origins':{v['id']:origins(v['id']) for v in data_nodes},'LLVM_expansion':dict(Counter(re.findall(r'@([\w.]+)', '\n'.join(v['text'] for v in data_nodes)))),'proof_scope':'TIR logical work vs straight-line live target-kernel SSA vs normalized conversion/function work; NOT final ISA or physical issue cost'}
