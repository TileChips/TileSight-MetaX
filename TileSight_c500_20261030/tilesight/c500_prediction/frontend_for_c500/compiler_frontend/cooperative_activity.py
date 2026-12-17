"""Closed native CTA activity proof: straight line plus one thread0 output arm.

No sample-at-thread0 inference. The entire CFG, direct physical thread-id SSA,
exact equality predicate and both successors are checked. Unknown predicates,
cycles, alternate exits or extra branches are unsupported. Counts are per CTA,
separate from source serial/vector/thread invocation domains.
"""
import re
from dataclasses import replace
from .parsers.value_work import demands,type_info
from ..execution_ir.schema import Expr
POLICY='proved native CTA instruction activity / logical source invocations per CTA'
def proof(fn,threads):
 if type(threads)!=int or threads<=0:raise ValueError('actual positive CTA threads required')
 blocks=tuple(fn['blocks']);ins=fn['instructions'];defs={i['result']:i for i in ins if i['result']};branches=[i for i in ins if i['opcode']=='br'];body=lambda i:i['text'].split(' = ',1)[-1]
 if len(blocks)==1 and not branches:return {'blocks':{blocks[0]:threads},'threads':threads,'leader':None,'scope':'complete straight-line native core'}
 def need(ok,why):
  if not ok:raise ValueError('unsupported cooperative native activity: '+why)
 need(len(blocks)==3 and len(branches)==2,'one acyclic native leader arm only');conditional=[i for i in branches if len(i['successors'])==2];need(len(conditional)==1,'one conditional branch');br=conditional[0];entry=blocks[0];need(br['block']==entry,'leader branch must end unconditional entry');m=re.match(r'br i1 %([\w.$]+), label %([\w.$]+), label %([\w.$]+)(?:,|$)',body(br));need(m is not None,'complete typed branch syntax');predicate=defs.get(m[1]);need(predicate is not None and predicate['opcode']=='icmp','direct integer leader predicate');cmp=re.fullmatch(r'icmp eq i32 %([\w.$]+), 0',body(predicate));need(cmp is not None,'exact physical thread==0, not data-dependent/sample-based activity');tid=defs.get(cmp[1]);need(tid is not None and tid['opcode']=='call' and tid['callees']==('llvm.mxc.thread.id.x',) and tid['block']==entry,'predicate operand must be actual direct native thread id');arm,merge=m[2],m[3];need(set(blocks)=={entry,arm,merge} and arm!=merge and br['successors']==(arm,merge),'complete true/false leader successor identity');other=next(i for i in branches if i is not br);need(other['block']==arm and other['successors']==(merge,),'leader arm rejoins exactly once');need(all(i['opcode']=='ret' for i in ins if i['block']==merge) and sum(i['opcode']=='ret' for i in ins)==1,'single common return; no hidden exit/merge computation');need(not any(i['opcode']=='phi' for i in ins),'fully unrolled leader domain has no hidden loop/path phi');return {'blocks':{entry:threads,arm:1,merge:threads},'threads':threads,'leader':{'thread':0,'thread_id_ssa':tid['result'],'predicate_ssa':predicate['result'],'branch_id':br['id'],'arm':arm,'merge':merge},'scope':'exact all physical threads vs single actual thread0, full acyclic CFG proof; not target-input branch assumption'}
def demands_cta(by,ll,parts,source_invocations,threads):
 if type(source_invocations)!=int or source_invocations<=0:raise ValueError('known source invocations per CTA required')
 fn=ll['reachable'][0];activity=proof(fn,threads);part={**fn,'instructions':[i for i in parts if i['opcode']!='br']};works,receipt=demands(by,{**ll,'reachable':[part]},source_invocations);index={str(i['line']):i for i in parts};out=[]
 for work in works:
  actual=sum(type_info(index[v.locator]['text'])[1]*activity['blocks'][index[v.locator]['block']] for v in work.source_instructions);out.append(replace(work,numerator=actual,actual_count=Expr('const','i64',value=actual),path_policy=POLICY))
 return tuple(out),activity
