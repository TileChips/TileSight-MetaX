"""Qualified native two-pass variance/std phase and primitive ownership facts.

Full C/native graph qualification precedes use. These facts are not IR/value
acceptance: independent source-authored structure and typed-work audits remain
mandatory. Nothing reads prior Program/prediction/target time.
"""
import re,struct
from .parsers.static import split_args
from .llvm_value_audit import syntax_typed,scalar_constant
from .cooperative_activity import proof as activity_proof
from .closed_sqrt import match_helpers

def describe(ll,N,threads=256,multiple_public_outputs=False):
 fn=ll['reachable'][0];ins=fn['instructions'];defs={i['result']:i for i in ins if i['result']};body=lambda i:i['text'].split(' = ',1)[-1];T=N//4096;activity=activity_proof(fn,threads)
 def need(ok,why):
  if not ok:raise ValueError('qualified variance native: '+why)
 def closure(roots,stop=()):
  used=set();stop=set(stop)
  def visit(key):
   key=key.removeprefix('%')
   if key in used or key in stop or key not in defs:return
   v=defs[key];used.add(key)
   if v['opcode']!='load':
    for x in v['operands']:visit(x)
  for x in roots:visit(x)
  return used
 def root(i):return syntax_typed(split_args(body(i)[6:])[0])[1].removeprefix('%')
 calls=[i for i in ins if set(i['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}];bars=[i for i in ins if 'llvm.mxc.barrier' in i['callees']];stores=[i for i in ins if i['opcode']=='store' and body(i).startswith('store float ') and 'ptr addrspace(3)' in body(i)];lanes=[i for i in ins if set(i['callees'])&{'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'}];need(len(calls)==14*T and len(stores)==4*T and len(lanes)==8*T and len(bars)==(10 if T==1 else 96),'exact two256helpers per each true source tile');private=[set(),set()];leaves=[set(),set()];final=[[],[]];maths=[{},{}];lane_parts=[[],[]];call_parts=[[],[]]
 for phase in range(2):
  for tile in range(T):
   index=phase*T+tile;owned=set();leaf=set()
   def reduce(key):
    if key in owned:return
    v=defs.get(key);need(v is not None,'private fold operand missing')
    if v['opcode']=='fadd':
     owned.add(key)
     for x in v['operands']:
      if x in defs:reduce(x)
    else:leaf.add(key)
   reduce(root(stores[index*2]));private[phase]|=owned;leaves[phase]|=leaf;cs=calls[index*7:(index+1)*7];call_parts[phase].extend(cs);routing=[syntax_typed(split_args(re.search(r'@llvm.mxc.bsm.bpermute\((.*)\)',v['text'])[1])[0])[1] for v in cs[:2]];ancestor=closure(routing);ls=[v for v in lanes if v['result'] in ancestor];need(len(ls)==4,'each256helper has disjoint four lane-id source sites');lane_parts[phase].extend(ls)
   first=root(stores[index*2+1]);need(defs[first]['opcode']=='fadd','second shared store contains first actual XORsum');maths[phase].setdefault('shared_add_0',set()).add(first);payload=syntax_typed(split_args(re.search(r'@llvm.mxc.bsm.bpermute\((.*)\)',cs[0]['text'])[1])[1])[1];bc=defs[payload.removeprefix('%')];need(bc['opcode']=='bitcast' and len(bc['operands'])==1,'first target exchange carries FP32 sharedsum bits');second=bc['operands'][0];need(defs[second]['opcode']=='fadd','actual second shared XORsum');maths[phase].setdefault('shared_add_1',set()).add(second)
   for k in (0,1,2,4,5,6):
    bcs=[v for v in ins if v['opcode']=='bitcast' and cs[k]['result'] in v['operands'] and body(v).endswith(' to float')];need(len(bcs)==1,'native exchange bitcast');adds=[v for v in ins if v['opcode']=='fadd' and bcs[0]['result'] in v['operands']];need(len(adds)==1,'one live actual FP32 butterfly add');value=adds[0]['result'];maths[phase].setdefault('lane_add_'+str(k),set()).add(value)
    if k==6:final[phase].append(value)
 need(len({i['id'] for phase in lane_parts for i in phase})==8*T,'unique native lane-helper ownership');need(len(leaves[0])==len(leaves[1])==16*T and all(defs[x]['opcode']=='fmul' and defs[x]['operands'][0]==defs[x]['operands'][1] for x in leaves[1]),'full16 scalar private inputs/squares perthread/tile');centers={defs[x]['operands'][0] for x in leaves[1]};need(all(defs[x]['opcode']=='fsub' for x in centers),'true centered deviations')
 def constant_mul(i,constant):
  if i['opcode']!='fmul':return None
  args=split_args(body(i)[len('fmul '):].replace('contract ',''))
  try:typ,value=syntax_typed(args[0]);numeric=scalar_constant(typ,args[1]).data
  except (ValueError,TypeError):return None
  return value.removeprefix('%') if numeric==constant else None
 means=[(v,constant_mul(v,1./N)) for v in ins if constant_mul(v,1./N) is not None];need(len(means)==1,'unique exact power2 first-pass normalization');mean=means[0][0]['result'];row_roots=[means[0][1]];need(all(mean in defs[x]['operands'] for x in centers),'every second-pass square depends on actual first-pass mean');outputs=[]
 for v in ins:
  if v['opcode']!='fdiv':continue
  args=split_args(body(v)[len('fdiv '):].replace('contract ',''))
  try:typ,left=syntax_typed(args[0]);denom=scalar_constant(typ,args[1]).data
  except (ValueError,TypeError):continue
  if denom==N-1:outputs.append((v,left.removeprefix('%')))
 need(len(outputs)==1,'actual unbiased final FP32fdiv, never guessed reciprocal multiply');scale=outputs[0][0]['result'];row_roots.append(outputs[0][1]);rows=[]
 for phase in range(2):
  owned=set();found=set()
  def row(k):
   if k in final[phase]:found.add(k);return
   if k in owned:return
   v=defs.get(k);need(v is not None and v['opcode']=='fadd','row carry consists only of selected tile helper outputs and FP32adds');owned.add(k)
   for x in v['operands']:
    if x in defs:row(x)
  row(row_roots[phase]);need(found==set(final[phase]),'row reduction accounts for every original source tile exactly once');rows.append(owned)
 squares=closure(leaves[1],{mean,*leaves[0]});second_inputs=set()
 for c in centers:
  left=next(v for v in defs[c]['operands'] if v!=mean);second_inputs|=closure((left,),leaves[0])
 square_only=squares-second_inputs;parts={'input1':closure(leaves[0]),'input2':second_inputs,'square':square_only,'private1':private[0],'private2':private[1],'row1':rows[0],'row2':rows[1],'mean':{mean}};payloads=[i['operands'][0] for i in ins if i['opcode']=='store' and 'ptr addrspace(1)' in body(i)];expected_outputs=2 if multiple_public_outputs else 1;need(len(payloads)==expected_outputs,'public scalar output store count');out=set()
 for payload in payloads:out|=closure((payload,),{row_roots[1],mean} if multiple_public_outputs else {row_roots[1]})
 csr=[i for i in ins if set(i['callees'])&{'llvm.mxc.gethwreg','llvm.mxc.sethwreg'}]
 for i in csr:out|=closure(i['operands'],{row_roots[1]})
 parts['output']=out;result={k:[v for v in ins if v['result'] in values] for k,values in parts.items()};oids={v['id'] for v in result['output']}|{v['id'] for v in csr};result['output']=[v for v in ins if v['id'] in oids]
 for phase in range(2):
  for key,values in maths[phase].items():result['p'+str(phase+1)+'_'+key]=[v for v in ins if v['result'] in values]
 seen=set()
 for key,values in result.items():
  owned={v['id'] for v in values if v['opcode'] not in ('load','phi','bitcast','addrspacecast','getelementptr')};need(not seen&owned,'duplicate primitive phase ownership '+key);seen|=owned
 sqrt=match_helpers(fn);need(len(sqrt)<=1,'at most one complete publicsqrt helper');return {'parts':result,'barriers':bars,'lanes':lane_parts,'calls':call_parts,'helper_final':final,'mean':mean,'output_division_ssa':scale,'output_divisor':float(N-1),'row_roots':row_roots,'activity':activity,'sqrt':sqrt,'scope':'full source-qualified native phases/typed primitive owners and exact CTA participation, not candidate IR semantic acceptance'}
