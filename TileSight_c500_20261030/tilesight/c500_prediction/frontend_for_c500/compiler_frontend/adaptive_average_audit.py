"""Independent scalar bin evidence/IR audit; no family assembler/Builder calls."""
from dataclasses import fields,is_dataclass
import re
from .adaptive_average_contract import validate_sources
from .adaptive_average_spatial import check_spatial
from .adaptive_average_values import check_values
from .boolean_buffer_audit import expected_buffers
from .strict_spec_audit import check_spec
from .additive_audit import C,S,E,L
from .llvm_value_audit import scalar_constant
from .cpu_memory_audit import quantize
from .rich_audit import bounded
from .address_audit import check_addresses
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

def audit(bundle,ir,alignment=()):
 by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});nodes={n.id:n for n in ir.nodes};lines=[];errors=[]
 def check(key,ok,detail):
  refs=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent scalarbin '+key,'selected core') for k in ('tir','compile_input','llvm'));lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else '?','source scalar bin/control/native full domain','compiled execution fact',tuple(nodes),None,detail,'mapped' if ok else 'conflict','' if ok else detail))
  if not ok:errors.append(Diagnostic('ADAPTIVE_AVERAGE_'+key.upper(),'error',detail,tuple(nodes),'blocks build/freeze/analyze'))
 try:
  validate_ir(ir);data,f=validate_sources(bundle);_,t,m,h,ll,r=data;K=f['K'];P=f['P'];H=f['H'];dt={'float16':'fp16','bfloat16':'bf16'}[f['dtype']];stage=ir.stages[0];check('launch_ABI',len(ir.stages)==1 and stage.role=='core' and stage.symbol==m['symbol'] and tuple(v.value for v in stage.grid)==t['grid'] and tuple(v.value for v in stage.block)==(256,1,1) and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((v.formal,v.actual,v.position) for v in stage.bindings)==h['bindings'],'separate actual device/core and public/host identity')
  actual=[(v.symbol,v.parameters,v.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in v.instructions]) for v in ir.native_functions];want=[(v['symbol'],v['parameters'],tuple(v['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in v['instructions']]) for v in ll['reachable']];check('native_complete',actual==want and ir.excluded_functions==ll['excluded_functions'],'complete typed native SSA/CFG/phi/loop/memory and helper reachability')
  def refs(v):
   if isinstance(v,SourceRef):yield v
   elif is_dataclass(v):
    for field in fields(v):yield from refs(getattr(v,field.name))
   elif isinstance(v,(tuple,list)):
    for z in v:yield from refs(z)
  hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};check('source_hashes',all(hashes.get(v.artifact_id)==v.sha256 for v in refs(ir)),'all semantic source identities pinned')
  spatial=check_spatial(by,t,m,ll,f);check('full_spatial_domain',spatial['status']=='pass',str(spatial));expected=expected_buffers(by,t,m)
  for key,typ in [('input_word',dt),('input_float','fp32'),('output_word',dt)]:expected[key]={'shape':(1,),'strides':(1,),'dtype':typ,'space':'private','alias':None,'offset':None}
  idx=E('add',E('mul',S('bx'),C(256)),S('tx'));plane=E('floordiv',idx,C(P*P));oh=E('mod',E('floordiv',idx,C(P)),C(P));ow=E('mod',idx,C(P));batch=E('floordiv',plane,C(f['C']));channel=E('mod',plane,C(f['C']));hs=E('floordiv',E('mul',oh,C(H)),C(P));ws=E('floordiv',E('mul',ow,C(H)),C(P));he=E('floordiv',E('add',E('mul',E('add',oh,C(1)),C(H)),C(P-1)),C(P));we=E('floordiv',E('add',E('mul',E('add',ow,C(1)),C(H)),C(P-1)),C(P));ih=E('add',hs,S('kh'));iw=E('add',ws,S('kw'));den=C(49.,'fp32') if P==1 else E('cast',E('mul',E('sub',he,hs),E('sub',we,ws)),t='fp32');guard=E('and',E('lt',S('kh'),C(7),t='bool'),E('lt',S('kw'),C(7),t='bool'),t='bool') if P==1 else E('and',E('lt',ih,he,t='bool'),E('lt',iw,we,t='bool'),t='bool');ds=('threads','bin_rows','bin_columns');domains={'threads':('threads','tx',256,'root'),'bin_rows':('serial','kh',K,'root'),'bin_columns':('serial','kw',K,'root')};controls={'thread_region':('parallel',('output_guard',),'threads',None,'root'),'output_guard':('if',('initialize_sum','bin_row_loop','normalize_average','round_output','store_output'),None,E('lt',idx,C(f['total']),t='bool'),'root'),'bin_row_loop':('for',('bin_column_loop',),'bin_rows',None,'root'),'bin_column_loop':('for',('bin_guard',),'bin_columns',None,'root'),'bin_guard':('if',('load_bin_word','promote_bin_word','ordered_sum'),None,guard,'root')};maths={
   'initialize_sum':(C(0.,'fp32'),(),('sum_val',),(C(0),),1,('threads',),'root'),
   'promote_bin_word':(E('cast',L('input_word',dt),t='fp32'),('input_word',),('input_float',),(C(0),),1,ds,'root'),
   'ordered_sum':(E('add',L('sum_val'),L('input_float'),t='fp32'),('sum_val','input_float'),('sum_val',),(C(0),),1,ds,'root'),
   'normalize_average':(E('div',L('sum_val'),den,t='fp32'),('sum_val',),('sum_val',),(C(0),),1,('threads',),'root'),
   'round_output':(E('cast',L('sum_val'),t=dt),('sum_val',),('output_word',),(C(0),),1,('threads',),'root')};moves={'load_bin_word':('x','input_word',(batch,channel,ih,iw),(C(0),),2,ds,'root',None),'store_output':('output_word','out',(C(0),),(batch,channel,oh,ow),2,('threads',),'root',None)};deps={('ordered_sum','ordered_sum','bin_column_loop',1),('ordered_sum','ordered_sum','bin_row_loop',1)}
  native=[i for fn in ll['reachable'] for i in fn['instructions']];muls=[i for i in native if i['opcode']=='fdiv'];check('native_scale',len(muls)==1 and scalar_constant('float',muls[0]['text'].split(', !',1)[0].split(',')[-1].strip()).data==quantize(K*K,'fp32'),'source exact49or100 bin denominator and actual FP32division denominator, no fitted scale');ins=muls[0];ref=SourceRef(by['llvm'].id,by['llvm'].receipt.sha256,'llvm',str(ins['line']),'compile_00/jit_00','static_parse');primitive=PrimitiveWork('normalize_native','native_div','fp32','fp32','cuda',1,1,'scalar_instruction_equivalent',(ref,),'source real bin denominator is proved49or100; actual compiler FP32division counts once','one native FP32division per participating output thread',C(1),0.);check_spec(ir,expected,controls,maths,moves,{},domains,deps,{},None,1,check,primitive_specs={'normalize_average':(primitive,)})
  weights=spatial['block_multiplicity'];fadds=sum(weights[i['block']] for i in native if i['opcode']=='fadd');check('native_ordered_sum_count',fadds==K*K,'actual native FADD count perthread is K*K; source serial domains and native unroll never multiplied twice')
  # Address formulae are already proved for every coordinate/native residue;
  # interval-only checker may overapproximate modulo correlations, retain its
  # diagnostic rather than using samples as the full-domain proof.
  ae=check_addresses(ir);check('IR_address_bounds',not ae,str(ae));check('resource',all(v.fact.origin=='direct_record' for v in ir.resources if v.name=='dynamic_shared_memory_bytes') and next(v.fact.value for v in ir.resources if v.name=='dynamic_shared_memory_bytes')==0,'actual no-shared scalar implementation');check('source_guards',{v.id for v in ir.alignments}>={'all_bin_guards_proved','native_row_unroll'},'real source conditions retained and native guard elimination/bin/unroll proof explained')
  if not errors:receipt=bounded(check_values,ir,by,t,m,ll,f,spatial);check('actual_IR_C_LLVM_values',receipt['status']=='pass',str(receipt))
 except Exception as ex:check('review_gap',False,type(ex).__name__+': '+str(ex))
 return EvidenceAudit('ts-c500.evidence-audit/2','partial' if errors else 'pass','independent-scalar-adaptive-average/1','full admitted source/C/native macro, full-space byte/coordinate/native recurrence proof, independent full candidate IR tree/types/buffers/addresses/control/carries/units and actual IR/C/LLVM finite values; no assembler or Builder',tuple(lines),tuple(errors),'original7->1/56->6 scalar bins only, all source guards retained/proved active; source/native FP32division with documented positive generic FP32capacity proxy; synthetic bounded values not all-input/ULP/FTZ/finalISA/physicalcost/originaltensor proof')
