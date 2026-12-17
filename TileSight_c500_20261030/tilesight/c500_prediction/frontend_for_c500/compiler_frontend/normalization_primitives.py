"""Source-qualified native normalization math refinement; no target timing."""
from dataclasses import replace
from ..execution_ir.schema import Expr,Alignment,Unknown
from .parsers.value_work import demands
from .normalization_native_facts import parts,RULE

def refine(ir,by,ll,f):
 selected,leader=parts(by,ll,f);ns={n.id:n for n in ir.nodes};buffers=ir.buffers
 if f['family']=='logsumexp':
  old=ns['logsumexp_output_value'];buf=next(b for b in ir.buffers if b.id=='out_local');key='native_log_value';buffers+=(replace(buf,id=key,storage_dtype='fp32',identity='native_allthread_log_result',sources=old.sources),)
  expr=old.expression.args[0].args[1];new=replace(old,id='logsumexp_log_value',types=replace(old.types,mathematical='fp32',storage='fp32',execution_work='fp32',program_pricing='fp32'),expression=expr,buffer_reads=('row_sum',),buffer_writes=(key,),destination_address=replace(old.destination_address,buffer=key),semantic_role='actual allthread native logf; final add/rounding is separately leader-only')
  ns[new.id]=new;ns[old.id]=replace(old,expression=replace(old.expression,args=(replace(old.expression.args[0],args=(old.expression.args[0].args[0],Expr('load','fp32',(Expr('const','i64',value=0),),buffer=key))),)),buffer_reads=('row_max',key),work=replace(old.work,domains=(),actual_executions=Expr('const','i64',value=1)),semantic_role='native thread0-only final correction/add/storage cast')
  root=ns['thread_region'];ns[root.id]=replace(root,children=tuple(new.id if k==old.id else k for k in root.children));arm=ns['logsumexp_thread0_store'];ns[arm.id]=replace(arm,children=(old.id,)+arm.children)
 for key,(part,den,unknown)in selected.items():
  ws,_=demands(by,{**ll,'reachable':[{**ll['reachable'][0],'instructions':[i for i in part if i['opcode']!='br']}]},den)
  if unknown:ws=tuple(replace(w,path_policy='reachable-path envelope',actual_count=Unknown('native data-dependent log branch; original values unavailable','explicit union of loop-free log-helper paths; not exact dynamic work'))for w in ws)
  ns[key]=replace(ns[key],primitive_work=tuple(ws))
 ordered=tuple(ns[n.id]for n in ir.nodes)+(tuple([ns['logsumexp_log_value']])if f['family']=='logsumexp'else())
 return replace(ir,nodes=ordered,buffers=buffers,rule_versions=ir.rule_versions+(RULE,),alignments=ir.alignments+(Alignment('native_normalization_value_ownership','native_value_demands',ir.stages[0].sources,tuple(selected),'exact full source-qualified SSA stages; native SFU exp2 plus typed CUDA range/format/log support owned once; source loops and values retained; data-dependent log helper uses explicit path envelope; final logsumexp add/cast leader-only: '+str(leader)),))
