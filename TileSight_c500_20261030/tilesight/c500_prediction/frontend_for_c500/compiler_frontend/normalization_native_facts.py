"""Closed source-qualified native value ownership for online normalization.

No timing/APE inputs. Exact SSA slices replace source expression proxies;
source loops, values, full native graph, memory and collectives stay explicit.
"""
from dataclasses import replace
from .parsers.value_work import demands
from .parsers.static import split_args
from .llvm_value_audit import syntax_typed
from ..execution_ir.schema import Expr,Alignment,Unknown
RULE='m2.cooperative_normalization_native_values/1'

def parts(by,ll,f):
 fn=ll['reachable'][0];ins=fn['instructions'];defs={i['result']:i for i in ins if i['result']};at={i['id']:k for k,i in enumerate(ins)}
 def need(ok,msg):
  if not ok:raise ValueError('normalization native values: '+msg)
 def only(items,msg):
  need(len(items)==1,msg+': '+str(len(items)));return items[0]
 def closure(roots,stop=(),controls=True):
  known=set();stop=set(stop)
  def walk(k):
   k=k.removeprefix('%')
   if k in known or k in stop or k not in defs:return
   n=defs[k];known.add(k)
   if n['opcode']!='load':
    for x in n['operands']:walk(x)
  for k in roots:walk(k)
  if controls:
   blocks={defs[k]['block']for k in known}
   for n in ins:
    if n['opcode']=='br'and len(n['successors'])==2 and n['block']in blocks and set(n['successors'])<=blocks:
     for x in n['operands']:walk(x)
  return [n for n in ins if n['result']in known]
 def root(n):return syntax_typed(split_args(n['text'].split(' = ',1)[-1][6:])[0])[1].removeprefix('%')
 stores=[i for i in ins if i['opcode']=='store'and i['text'].split(' = ',1)[-1].startswith('store float ')and'ptr addrspace(3)'in i['text']]
 need(len(stores)==4,'two helper stages retain4actual shared stores')
 def leaves(key,op):
  seen=set();out=set()
  def walk(k):
   if k in seen:return
   seen.add(k);n=defs.get(k)
   if n is not None and (n['opcode']==op if op!='max'else 'llvm.maxnum.f32'in n['callees']):
    for x in n['operands']:
     if x in defs:walk(x)
   elif n is not None:out.add(k)
  walk(key);return out
 eroots=leaves(root(stores[2]),'fadd');need(len(eroots)==16 and all('llvm.mxc.expadd.f32.i32'in defs[k]['callees']for k in eroots),'sixteen actual stabilized expf results feed private sum')
 ends=[i for i in ins if i['result']in eroots]
 # Stop precisely at the16 input subtractions; their inputs are row state/input values.
 subkeys=set()
 def exp_input(n):
  seen=set();todo=[n['result']];found=[]
  while todo:
   k=todo.pop()
   if k in seen:continue
   seen.add(k);v=defs.get(k)
   if not v:continue
   if v['opcode']=='fsub':found.append(v);continue
   todo.extend(x for x in v['operands']if x in defs)
  return only(found,'expf must consume one source subtraction')
 subtractions=[exp_input(n)for n in ends];curmax=only(list({v['operands'][1]for v in subtractions}),'unique online row maximum');inputs={v['operands'][0]for v in subtractions};need(len(inputs)==16,'sixteen distinct promoted inputs')
 tile_exp=closure(eroots,inputs|{curmax},False);need(len(tile_exp)==160,'16*(sub+9 native expf instructions)')
 promoted=closure(inputs,controls=False)
 calls=[i for i in ins if set(i['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}];need(len(calls)==14,'two full7-call helpers')
 bc=only([i for i in ins if i['opcode']=='bitcast'and calls[-1]['result']in i['operands']and i['text'].split(' = ',1)[-1].endswith(' to float')],'last sum exchange float view')
 final=only([i for i in ins if i['opcode']=='fadd'and bc['result']in i['operands']],'last sum helper addition')
 row=only([i for i in ins if i['opcode']=='fadd'and final['result']in i['operands']],'online sum update consumes actual helper result')
 rowpart=closure((row['result'],),{curmax,final['result']}|{n['result']for n in ins if n['opcode']=='phi'},False)
 need(sum('llvm.mxc.expadd.f32.i32'in n['callees']for n in rowpart)==1,'one rescale expf per source tile')
 result={'promote_tile':(promoted,16,False),'stabilized_tile_exp':(tile_exp,16,False),'update_row_sum':(rowpart,1,False)};leader=None
 barriers=[i for i in ins if 'llvm.mxc.barrier'in i['callees']]
 if f['family']=='logsumexp':
  public=only([i for i in ins if i['opcode']=='store'and'ptr addrspace(1)'in i['text']],'one scalar public store');payload=root(public);allout=closure((payload,),{row['result'],curmax});blocks=fn['blocks'];pred={b:set()for b in blocks}
  for i in ins:
   for b in i['successors']:pred[b].add(i['block'])
  dom={b:({b}if b==blocks[0]else set(blocks))for b in blocks}
  changed=True
  while changed:
   changed=False
   for b in blocks[1:]:
    v={b}|(set.intersection(*(dom[p]for p in pred[b]))if pred[b]else set())
    if v!=dom[b]:dom[b]=v;changed=True
  tids={i['result']for i in ins if i['callees']==('llvm.mxc.thread.id.x',)};tests=[]
  import re
  for i in ins:
   if i['opcode']=='icmp'and any(re.fullmatch(r'icmp eq i32 %'+re.escape(t)+r', 0',i['text'].split(' = ',1)[-1])for t in tids):tests.append(i)
  test=only(tests,'one exact native thread0 branch');br=only([i for i in ins if i['opcode']=='br'and test['result']in i['operands']and len(i['successors'])==2],'thread0 true/false successors');arm=br['successors'][0];active={b for b in blocks if arm in dom[b]};need(public['block']in active,'public store dominated by actual thread0 arm')
  tail=[i for i in allout if i['block']in active];log=[i for i in allout if i['block']not in active];need(log and tail,'log and leader cast/add phases distinct');result['logsumexp_log_value']=(log,1,True);result['logsumexp_output_value']=(tail,1,False);leader={'branch':br['id'],'predicate':test['id'],'arm':arm,'blocks':sorted(active)}
 else:
  need(len(barriers)==12,'two output barriers');start,end=at[barriers[10]['id']],at[barriers[11]['id']];phase=ins[start+1:end];need(sum('llvm.mxc.expadd.f32.i32'in i['callees']for i in phase)==(16 if f['family']=='softmax'else 0),'actual output exponential count')
  if f['family']=='softmax':
   extra=only([i for i in ins if i['opcode']=='fdiv'and row['result']in i['operands']],'one source inverse sum FP32 division')['result']
  else:
   from collections import Counter
   rhs=Counter(i['operands'][1]for i in phase if i['opcode']=='fsub'and len(i['operands'])==2)
   extra=only([k for k,v in rhs.items()if v==16 and k!=curmax and k in defs],'one repeated output log-sum operand')
  precomputed=closure((extra,),{row['result'],curmax});claimed={i['id']for i in precomputed}
  phase=[i for i in phase if i['id']not in claimed]
  result['output_element_value']=(phase,16,False)
  result['softmax_inverse_sum'if f['family']=='softmax'else'log_softmax_log_sum']=(precomputed,1,f['family']=='log_softmax')
  tail=ins[end+1:];shared=[i for i in tail if i['opcode']=='store'and'ptr addrspace(3)'in i['text']];need(len(shared)==4,'four packed output shared stores per thread')
  source=set(i['result']for i in phase if i['result']);output=closure(tuple(root(i)for i in shared),source|{row['result'],curmax},False);csr=[i for i in tail if set(i['callees'])&{'llvm.mxc.gethwreg','llvm.mxc.sethwreg'}];ids={i['id']for i in output+csr};result['output_storage_cast']=([i for i in ins if i['id']in ids],16,False)
 # A primitive source instruction can belong to only one value stage.
 seen=set()
 for key,(part,den,unknown)in result.items():
  work,_=demands(by,{**ll,'reachable':[{**fn,'instructions':[i for i in part if i['opcode']!='br']}]},den);refs={r.locator for w in work for r in w.source_instructions};need(not seen&refs,'duplicate primitive owners '+key);seen|=refs
 return result,leader
