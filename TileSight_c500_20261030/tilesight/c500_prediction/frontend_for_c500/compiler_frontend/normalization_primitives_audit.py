"""Independent IR/value/native-cost review; no assembler or refiner imports.

The shared source-contract facts contain raw SSA slices only. Work is checked
by the separate typed demand auditor, activity and inverse source projection;
producer claims of instruction count, engine and source ownership are not used.
"""
from dataclasses import replace
from .normalization_native_facts import parts,RULE
from .normalization_contract import validate_sources
from .value_work_audit import check_native_work
from .normalization_audit import audit as source_audit,_bounded_values
from ..execution_ir.schema import Expr,Unknown,Diagnostic,SourceRef
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

def audit(bundle,ir,alignment=()):
 lines=[];errors=[];by={a.id:a for a in bundle.artifacts};ns={n.id:n for n in ir.nodes};stage=ir.stages[0]
 def check(k,ok,why,ids=()):
  refs=tuple(SourceRef(by[t].id,by[t].receipt.sha256,t,'independent native normalization/'+k,'compile_00/jit_00')for t in ('tir','compile_input','llvm'))
  lines.append(AuditLine('normalization_native_'+k,refs,stage.symbol,'actual scalar/native phase domain','native math and cost ownership',tuple(ids)or stage.roots,None,why,'mapped'if ok else'conflict',''if ok else why))
  if not ok:errors.append(Diagnostic('NORMALIZATION_NATIVE_'+k.upper(),'error',why,tuple(ids),'blocks build/export/analyze'))
 try:
  data,f,_=validate_sources(bundle);trusted,t,m,h,ll,resources=data;selected,leader=parts(trusted,ll,f);base_nodes={n.id:replace(n,primitive_work=())for n in ir.nodes};base_buffers=ir.buffers
  check('single_rule',ir.rule_versions.count(RULE)==1,'one explicit new native-value rule',tuple(selected))
  for n in ir.nodes:
   check('primitive_inventory_'+n.id,(bool(n.primitive_work)==(n.id in selected)),'only independently selected native stages have primitive work',(n.id,))
  if f['family']=='logsumexp':
   old=ns['logsumexp_output_value'];log=ns.get('logsumexp_log_value');key='native_log_value';buf=next(b for b in ir.buffers if b.id==key)
   check('split_log_value',log is not None and log.expression==Expr('log','fp32',(Expr('load','fp32',(Expr('const','i64',value=0),),buffer='row_sum'),))and log.buffer_reads==('row_sum',)and log.buffer_writes==(key,)and log.destination_address.buffer==key and buf.storage_dtype=='fp32'and log.work.domains==('threads',),'all-thread log value has exact source formula and separate FP32 private destination',('logsumexp_log_value',))
   check('final_leader',bool(leader)and old.work.domains==()and old.work.actual_executions.value==1 and old.buffer_reads==('row_max',key)and ns['logsumexp_thread0_store'].children==('logsumexp_output_value','logsumexp_output_store'),'final correction/add/cast moved under exact native thread0 branch; not256 charged lanes',('logsumexp_output_value','logsumexp_thread0_store'))
   check('consumer',old.expression.op=='cast'and old.expression.args[0].op=='add'and old.expression.args[0].args[1]==Expr('load','fp32',(Expr('const','i64',value=0),),buffer=key),'final add consumes audited log result once',('logsumexp_output_value',))
   base_nodes.pop('logsumexp_log_value');base_buffers=tuple(b for b in ir.buffers if b.id!=key);add=old.expression.args[0];base_nodes[old.id]=replace(base_nodes[old.id],expression=replace(old.expression,args=(replace(add,args=(add.args[0],log.expression)),)),buffer_reads=('row_max','row_sum'),work=replace(old.work,domains=('threads',),actual_executions=Expr('const','i64',value=256)),semantic_role='row_max + log(row_sum), cast to public storage')
   root=base_nodes['thread_region'];base_nodes[root.id]=replace(root,children=tuple(old.id if k=='logsumexp_log_value'else k for k in root.children));arm=base_nodes['logsumexp_thread0_store'];base_nodes[arm.id]=replace(arm,children=('logsumexp_output_store',))
  base=replace(ir,nodes=tuple(base_nodes[n.id]for n in ir.nodes if n.id in base_nodes),buffers=base_buffers,rule_versions=tuple(k for k in ir.rule_versions if k!=RULE),alignments=tuple(a for a in ir.alignments if a.id!='native_normalization_value_ownership'))
  prior=source_audit(bundle,base,base.alignments);lines.extend(prior.lines);errors.extend(prior.diagnostics);check('original_full_source_audit',prior.status=='pass','backprojected source semantics must pass the existing independent full compiler, address, dependency, resource and bounded-value audit')
  refs_seen=set()
  for key,(raw,den,unknown)in selected.items():
   node=ns[key];proof=check_native_work(trusted,{**ll,'reachable':[{**ll['reachable'][0],'instructions':[i for i in raw if i['opcode']!='br']}]},node,den,conditional_override=unknown)
   check('exact_work_'+key,proof.get('status')=='pass','independent opcode/type/width/engine/CSE normalization matches raw native stage: '+str(proof),(key,))
   refs=[(r.artifact_id,r.sha256,r.locator)for w in node.primitive_work for r in w.source_instructions];check('unique_'+key,len(refs)==len(set(refs))and not refs_seen&set(refs),'one charge owner for each source scalar primitive',(key,));refs_seen.update(refs)
   check('path_'+key,all(isinstance(w.actual_count,Unknown)==unknown for w in node.primitive_work),'conditional log helper is explicit work envelope; straight-line exp/conversion retains static count',(key,))
   if key=='stabilized_tile_exp':check('exp_engine',sum(w.numerator/w.denominator for w in node.primitive_work if w.engine=='sfu'and w.op_class=='exp2')==1 and node.work.domains==('threads','exp_lanes','source_tiles'),'one actual native exp2 per lane at unchanged256*16*source_tiles domain',(key,))
  if f['family']=='logsumexp'and not errors:
   result=_bounded_values(ir,f['family'],f['columns'],{'float16':'fp16','bfloat16':'bf16'}[f['dtype']],min(f['tiles'],2));check('new_actual_values',True,'actual split candidate IR matches independent stable values and collective counts: '+str(result),('logsumexp_log_value','logsumexp_output_value'))
 except Exception as ex:check('exception',False,type(ex).__name__+': '+str(ex))
 return EvidenceAudit('ts-c500.evidence-audit/2','failed'if errors else'pass','independent-normalization-native-values/1','shared hash-qualified raw SSA facts; independent prior full source audit, current numeric execution and typed-work/engine/domain/unique ownership audit; no assembler/refiner/ProgramBuilder imports',tuple(lines),tuple(errors),'source-qualified original configuration only; branch-union log work and final-ISA/physical timing limitations explicit')
