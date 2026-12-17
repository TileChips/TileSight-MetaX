"""Pure qualified native data/phase facts for two shifted-moment row reductions.

Reads admitted parsed SSA only, never IR/Program/timing. Fact partitions are
not semantic acceptance; independent IR specification/value review is required.
"""
import re
from .parsers.static import split_args
from .llvm_value_audit import syntax_typed,scalar_constant
from .closed_rsqrt import match_helpers

def describe(ll,parameters,N,padded_N=None):
 fn=ll['reachable'][0];ins=fn['instructions'];defs={i['result']:i for i in ins if i['result']};pos={i['id']:k for k,i in enumerate(ins)}
 def need(ok,why):
  if not ok:raise ValueError('qualified shifted native facts: '+why)
 def body(i):return i['text'].split(' = ',1)[-1]
 def closure(roots,stop=()):
  used=set();stop=set(stop)
  def visit(key):
   key=key.removeprefix('%')
   if key in used or key in stop or key not in defs:return
   item=defs[key];used.add(key)
   if item['opcode']=='load':return
   for key in item['operands']:visit(key)
  for key in roots:visit(key)
  return used
 calls=[i for i in ins if set(i['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}];lanes=[i for i in ins if set(i['callees'])&{'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'}];bars=[i for i in ins if 'llvm.mxc.barrier' in i['callees']];stores=[i for i in ins if i['opcode']=='store' and body(i).startswith('store float ') and 'ptr addrspace(3)' in body(i)];need(len(calls)==14 and len(lanes)==8 and len(bars)==5 and len(stores)==2,'exact two128thread shared/native helper domain');private=[];leaves=[];helper_final=[];lane_parts=[]
 branch_sites=[i for i in ins if i['opcode']=='br' and len(i['successors'])>1]
 if padded_N>N:
  need(len(branch_sites)==4,'padded native branch inventory must contain exactly two input/output guard pairs');by_result={i['result']:i for i in ins if i['result']};comparisons=[]
  for branch in branch_sites:
   cond=branch['operands'][0];cmp=by_result.get(cond);need(cmp is not None and cmp['opcode']=='icmp','padded native conditional must be an SSA integer comparison')
   match=re.fullmatch(r'%[^ ]+ = icmp ult i32 (%[^,]+), (\d+)',cmp['text']);need(match is not None,'padded native compare must be an unsigned thread-id limit')
   coord=by_result.get(match[1].removeprefix('%'));need(coord is not None and coord['opcode']=='call' and 'llvm.mxc.thread.id.x' in coord['callees'],'padded native compare must use actual threadIdx.x')
   comparisons.append((branch['id'],int(match[2])))
  need(sorted(v for _,v in comparisons)==[68,68,196,196],'padded native guards must preserve first 128 and second 68 vector issuers');conditional_branches=tuple(i['id'] for i in branch_sites)
 else:
  need(not branch_sites,'unmasked shifted norm domain has unexpected conditional native branch');conditional_branches=()
 for k in range(2):
  _,root=syntax_typed(split_args(body(stores[k])[6:])[0]);owned=set();leaf=set()
  def reduce(key):
   key=key.removeprefix('%')
   if key in owned:return
   item=defs.get(key);need(item is not None,'private reduction root/operand absent')
   if item['opcode'] in ('fadd','phi'):
    owned.add(key)
    for v in item['operands']:
     if v in defs:reduce(v)
   else:leaf.add(key)
  reduce(root);need(all(defs[v]['opcode']=='fadd' or defs[v]['opcode']=='phi' for v in owned),'unexpected private sum type');private.append(owned);leaves.append(leaf);last=calls[k*7+6];bc=[v for v in ins if v['opcode']=='bitcast' and last['result'] in v['operands'] and body(v).endswith(' to float')];need(len(bc)==1,'last helper value bitcast');add=[v for v in ins if v['opcode']=='fadd' and bc[0]['result'] in v['operands']];need(len(add)==1,'last helper live FP32add');helper_final.append(add[0]['result']);parents=set().union(*(closure(v['operands']) for v in calls[k*7:k*7+2]));part=[i for i in lanes if i['result'] in parents];need(len(part)==4,'each helper native lane-id provenance');lane_parts.append(part)
 need(not private[0]&private[1] and {v['id'] for v in lane_parts[0]}.isdisjoint(v['id'] for v in lane_parts[1]),'disjoint phase arithmetic/lane work ownership');centers=leaves[0];squares=leaves[1];padded_N=N if padded_N is None else padded_N;need(padded_N>=N and padded_N%128==0 and len(centers)==len(squares)==padded_N//128,'complete private centered/squared padded value leaves')
 if padded_N>N:
  center_subs=set(centers);carriers=set()
  for key in center_subs:
   item=defs.get(key);need(item is not None and item['opcode']=='fsub','padded center valid branch must be a subtraction')
   phis=[]
   for candidate in ins:
    if candidate['opcode']!='phi':continue
    values=[v for v in candidate['operands'] if v in defs]
    if values==[key] and ('0.000000e+00' in candidate['text'] or '0.0' in candidate['text']):phis.append(candidate)
   need(len(phis)==1,'padded center must preserve selected subtraction-or-zero phi')
   carriers.add(phis[0]['result'])
  need(all(defs[v]['opcode']=='fmul' and defs[v]['operands'][0]==defs[v]['operands'][1] and defs[v]['operands'][0] in carriers for v in squares),'padded square must consume the mask-preserving centered phi twice');center_values=carriers
 else:
  center_subs=centers;center_values=centers
  need(all(defs[v]['opcode']=='fsub' for v in centers) and all(defs[v]['opcode']=='fmul' for v in squares),'complete private centered/squared value leaves')
 shift=set()
 for v in center_subs:
  args=split_args(body(defs[v])[len('fsub '):].replace('contract ',''));_,left=syntax_typed(args[0]);right=args[1].strip();need(left.startswith('%') and right.startswith('%'),'centered input/shift SSA operands');shift.add(right[1:])
 need(len(shift)==1,'one shared row shift');shift=next(iter(shift))
 if padded_N==N:
  for v in squares:need(len(defs[v]['operands'])==2 and defs[v]['operands'][0]==defs[v]['operands'][1] and defs[v]['operands'][0] in center_values,'square consumes same centered value twice')
 mean=[]
 for v in ins:
  if v['opcode']=='fmul' and helper_final[0] in v['operands']:
   args=split_args(body(v)[len('fmul '):].replace('contract ',''))
   try:constant=scalar_constant('float',args[1]).data
   except (ValueError,TypeError):continue
   if constant==1./N:mean.append(v)
  elif padded_N>N and v['opcode']=='fdiv' and v['operands'] and v['operands'][0]==helper_final[0]:
   args=split_args(body(v)[len('fdiv '):].replace('contract ',''))
   try:constant=scalar_constant('float',args[1]).data
   except (ValueError,TypeError):continue
   if constant==float(N):mean.append(v)
 need(len(mean)==1,'unique power2 mean normalization');mean=mean[0]['result'];rsqrt=match_helpers(fn);need(len(rsqrt)==1,'one complete public rsqrtf graph');rstd=rsqrt[0]['output'];parammap=dict(zip(fn['parameters'],parameters))
 def pointer(key,seen=()):
  key=key.removeprefix('%')
  if key in parammap:return parammap[key]
  if key in seen or key not in defs:return None
  item=defs[key]
  if item['opcode'] in ('addrspacecast','bitcast'):
   _,v=syntax_typed(body(item).split(' ',1)[1].rsplit(' to ',1)[0]);return pointer(v,seen+(key,))
  if item['opcode']=='getelementptr':
   fields=split_args(re.sub(r'^getelementptr\s+(?:inbounds\s+)?','',body(item)))
   try:_,v=syntax_typed(fields[1]);return pointer(v,seen+(key,))
   except (ValueError,IndexError):return None
  return None
 def loaded_roots(key):
  result=set()
  for x in closure((key,)):
   v=defs[x]
   if v['opcode']=='load':
    _,ptr=syntax_typed(split_args(body(v)[5:])[1]);result.add(pointer(ptr))
  return result
 preload={}
 for root in ('weight','bias'):
  candidates=[v for v in ins if (v['opcode']=='call' and 'llvm.convert.from.fp16.f32' in v['callees'] or v['opcode']=='bitcast' and body(v).endswith(' to float')) and loaded_roots(v['result'])=={root}]
  if len(candidates)==1:preload[root]=candidates[0]['result']
 scale=None
 if preload:
  need(set(preload)=={'weight','bias'},'both scalar row affine inputs required');scales=[v for v in ins if v['opcode']=='fmul' and set(v['operands'])=={rstd,preload['weight']}];need(len(scales)==1,'one scalar instance scale*rstd');scale=scales[0]['result']
 output_roots=[];csr=[]
 for v in ins:
  if v['opcode']=='store':
   fields=split_args(body(v)[6:]);_,ptr=syntax_typed(fields[1])
   if pointer(ptr)=='y':output_roots.extend(v['operands'][:1])
  if set(v['callees'])&{'llvm.mxc.gethwreg','llvm.mxc.sethwreg'}:csr.append(v)
 need(bool(output_roots),'actual public output store payload');stops={*centers,mean,rstd,*preload.values()}
 if scale:stops.add(scale)
 output=closure(output_roots,stops)|closure([v['result'] for v in csr if v['result']],stops)
 for v in csr:
  output|=closure(v['operands'],stops)
 # Void CSR calls have no result SSA but remain actual primitive instructions.
 output_ids={defs[v]['id'] for v in output}|{v['id'] for v in csr};parts={'shift':closure((shift,)),'center':closure(center_subs,{shift}),'square':set(squares),'private1':private[0],'private2':private[1],'rstd':closure((rstd,),{mean,*helper_final}),'output':output}
 for root,key in preload.items():parts[root]=closure((key,))
 if scale:parts['scale']={scale}
 parts['mean']={mean};part_ins={k:[v for v in ins if v['result'] in values] for k,values in parts.items()};part_ins['output']=[v for v in ins if v['id'] in output_ids]
 value_owners={}
 for key,rows in part_ins.items():
  for v in rows:
   if v['opcode'] in ('load','phi','bitcast','addrspacecast'):continue
   need(v['id'] not in value_owners,'native value instruction has multiple phase owners '+v['id']);value_owners[v['id']]=key
 return {'function':fn,'parts':part_ins,'calls':(calls[:7],calls[7:]),'lanes':lane_parts,'barriers':bars,'scratch_stores':stores,'mean':mean,'rstd':rstd,'helper_final':helper_final,'shift':shift,'scale':scale,'preload':preload,'conditional_branches':conditional_branches,'scope':'qualified actual SSA data/phase partition; padded conditional branches are exact threadIdx.x<196/<68 guards and their numerical cost uses an explicit reachable-block envelope; helper/nativeaddress/physical/boundedvalue review still mandatory'}
