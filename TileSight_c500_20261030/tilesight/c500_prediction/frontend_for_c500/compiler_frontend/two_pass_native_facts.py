"""Qualified parsed two-pass reduction data partitions, no IR/Builder dependency."""
import re
from .parsers.static import split_args
from .llvm_value_audit import syntax_typed,scalar_constant
from .closed_rsqrt import match_helpers

def describe(ll,parameters,N,expected_barriers=None,mean_denominator=None,output_window_barriers=None,
             unique_work_ownership=False):
 """Partition two-pass SSA by source extent and valid-value denominator.

 ``N`` is the serial source-domain extent. Padded kernels may reduce a larger
 tile while dividing by fewer valid values, so that denominator is separately
 pinned to the native scalar constant.
 """
 fn=ll['reachable'][0];ins=fn['instructions'];defs={v['result']:v for v in ins if v['result']};body=lambda v:v['text'].split(' = ',1)[-1]
 def need(ok,why):
  if not ok:raise ValueError('qualified two-pass native: '+why)
 def closure(keys,stop=()):
  used=set();stop=set(stop)
  def visit(k):
   k=k.removeprefix('%')
   if k in used or k in stop or k not in defs:return
   v=defs[k];used.add(k)
   if v['opcode']!='load':
    for x in v['operands']:visit(x)
  for k in keys:visit(k)
  return used
 calls=[i for i in ins if set(i['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}];bars=[i for i in ins if 'llvm.mxc.barrier' in i['callees']];stores=[i for i in ins if i['opcode']=='store' and body(i).startswith('store float ') and 'ptr addrspace(3)' in body(i)];lanes=[i for i in ins if set(i['callees'])&{'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'}];expected_barriers=expected_barriers if expected_barriers is not None else (5 if N==4096 else 9);mean_denominator=float(N if mean_denominator is None else mean_denominator);need(mean_denominator>0,'positive valid-value mean denominator');need(len(calls)==14 and len(stores)==2 and len(lanes)==8 and len(bars)==expected_barriers,'complete two128helper collective domain');private=[];leaves=[];final=[];lane_parts=[]
 for k in range(2):
  _,root=syntax_typed(split_args(body(stores[k])[6:])[0]);owned=set();leaf=set()
  def reduce(key):
   key=key.removeprefix('%')
   if key in owned:return
   v=defs.get(key);need(v is not None,'source reduction operand/root missing')
   if v['opcode'] in ('fadd','phi'):
    owned.add(key)
    for x in v['operands']:
     if x in defs:reduce(x)
   else:leaf.add(key)
  reduce(root);private.append(owned);leaves.append(leaf);last=calls[k*7+6];bc=[v for v in ins if v['opcode']=='bitcast' and last['result'] in v['operands'] and body(v).endswith(' to float')];need(len(bc)==1,'helper result bitcast');adds=[v for v in ins if v['opcode']=='fadd' and bc[0]['result'] in v['operands']];need(len(adds)==1,'helper final live FP32add');final.append(adds[0]['result']);parents=set().union(*(closure((syntax_typed(split_args(re.search(r'@llvm.mxc.bsm.bpermute\((.*)\)',v['text'])[1])[0])[1],)) for v in calls[k*7:k*7+2]));ls=[v for v in lanes if v['result'] in parents];need(len(ls)==4,'four native lane-id sites perhelper');lane_parts.append(ls)
 need({i['id'] for i in lane_parts[0]}.isdisjoint(i['id'] for i in lane_parts[1]),'helper lane identity ownership overlap');means=[]
 for v in ins:
  if v['opcode']=='fmul' and final[0] in v['operands']:
   args=split_args(body(v)[len('fmul '):].replace('contract ',''))
   try:constant=scalar_constant('float',args[1]).data
   except (ValueError,TypeError):continue
   if constant==1./mean_denominator:means.append(v)
  elif v['opcode']=='fdiv' and v['operands'] and v['operands'][0]==final[0]:
   args=split_args(body(v)[len('fdiv '):].replace('contract ',''))
   try:constant=scalar_constant('float',args[1]).data
   except (ValueError,TypeError):continue
   if constant==mean_denominator:means.append(v)
 need(len(means)==1,'exact valid-value mean denominator');mean=means[0]['result'];matches=match_helpers(fn);need(len(matches)==1,'whole publicrsqrt helper');rstd=matches[0]['output'];need(all(defs[v]['opcode']=='fmul' and len(defs[v]['operands'])==2 and defs[v]['operands'][0]==defs[v]['operands'][1] for v in leaves[1]),'second centered square leaves');centers={defs[v]['operands'][0] for v in leaves[1]};need(all(defs[v]['opcode']=='fsub' and mean in defs[v]['operands'] for v in centers),'all squares depend on actual first-pass mean');parts={'input1':closure(leaves[0]),'squares':closure(leaves[1],{mean,*leaves[0]}),'private1':private[0],'private2':private[1],'mean':{mean},'rstd':closure((rstd,),{*final,mean})};parammap=dict(zip(fn['parameters'],parameters))
 def pointer(k,seen=()):
  k=k.removeprefix('%')
  if k in parammap:return parammap[k]
  if k in seen or k not in defs:return None
  v=defs[k]
  if v['opcode'] in ('addrspacecast','bitcast'):
   _,x=syntax_typed(body(v).split(' ',1)[1].rsplit(' to ',1)[0]);return pointer(x,seen+(k,))
  if v['opcode']=='getelementptr':
   import re
   fields=split_args(re.sub(r'^getelementptr\s+(?:inbounds\s+)?','',body(v)));_,x=syntax_typed(fields[1]);return pointer(x,seen+(k,))
  return None
 roots=[];csr=[];output_window_ids=None
 for v in ins:
  if v['opcode']=='store':
   _,ptr=syntax_typed(split_args(body(v)[6:])[1])
   if pointer(ptr)=='y':roots.extend(v['operands'][:1])
  if set(v['callees'])&{'llvm.mxc.gethwreg','llvm.mxc.sethwreg'}:csr.append(v)
 if not roots and output_window_barriers is not None:
  first,last=output_window_barriers
  need(0 <= first < last < len(bars),'output barrier window outside native barrier sequence')
  positions={v['id']:i for i,v in enumerate(ins)}
  start=positions[bars[first]['id']];stop=positions[bars[last]['id']]
  need(start < stop,'output barrier window is reversed')
  # Some kernels materialize public output with shared-to-global memcpy rather
  # than a scalar store rooted at `y`. Use the compiler-observed source phase
  # between two CTA barriers, and exclude the final memcpy itself from math.
  output_window_ids={v['id'] for v in ins[start+1:stop]}
  roots=[v['result'] for v in ins[start+1:stop] if v['result']]
 need(bool(roots) or output_window_ids,'actual public output payload');stops={mean,rstd,*leaves[0],*centers};out=closure(roots,stops)|closure([v['result'] for v in csr if v['result']],stops)
 for v in csr:out|=closure(v['operands'],stops)
 parts['output']=out;part_ins={k:[v for v in ins if v['result'] in values] for k,values in parts.items()}
 output_prior_owned={}
 if output_window_ids is not None:
  # The source interval also contains a compiler-inlined rounding step from
  # the already-owned rsqrt helper. Keep that value in its first semantic
  # owner and exclude it from the affine-output cost partition.
  costable=lambda v:v['opcode'] not in ('load','phi','bitcast','addrspacecast','getelementptr')
  for key,values in part_ins.items():
   if key=='output':continue
   owned={v['id'] for v in values if costable(v)}
   overlap=output_window_ids&owned
   if overlap:output_prior_owned[key]=tuple(sorted(overlap))
  output_window_ids-=set().union(*(set(v) for v in output_prior_owned.values())) if output_prior_owned else set()
  part_ins['output']=[v for v in ins if v['id'] in output_window_ids]
 else:
  outids={v['id'] for v in part_ins['output']}|{v['id'] for v in csr};part_ins['output']=[v for v in ins if v['id'] in outids]
 seen=set();unique_prior_owned={}
 for key,values in list(part_ins.items()):
  owned={v['id'] for v in values if v['opcode'] not in ('load','phi','bitcast','addrspacecast','getelementptr')}
  overlap=seen&owned
  if overlap and not unique_work_ownership:need(False,'native phase work overlap '+key)
  if overlap:
   unique_prior_owned[key]=tuple(sorted(overlap))
   part_ins[key]=[v for v in values if v['id'] not in overlap]
   owned-=overlap
  seen|=owned
 conditional_branches=tuple(i['id'] for i in ins if i['opcode']=='br' and len(i['successors'])>1)
 return {'parts':part_ins,'calls':(calls[:7],calls[7:]),'barriers':bars,'lanes':lane_parts,'helper_final':final,'mean':mean,'rstd':rstd,'conditional_branches':conditional_branches,'output_prior_owned':output_prior_owned,'unique_prior_owned':unique_prior_owned,'scope':'raw qualified static SSA association; output-window/common-subexpression work remains in its first declared owner; independent authored IR and nativework/value/Program gates still required'}
