"""Independent complete source/IR boolean execution audit, never assembler calls."""
from dataclasses import fields,is_dataclass
from .boolean_contract import validate_sources
from .boolean_buffer_audit import expected_buffers
from .boolean_native_audit import predicate_spec,check_counts
from .boolean_value_audit import check_values
from .strict_spec_audit import check_spec
from .additive_audit import C,S,E,L
from .address_audit import check_addresses
from .parsers.maca_expressions import copy_accesses
from .rich_audit import bounded
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

def audit(bundle,ir,alignment=()):
 by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});nodes={n.id:n for n in ir.nodes};lines=[];errors=[]
 def check(key,ok,detail):
  refs=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent boolean '+key,'selected core') for k in ('tir','compile_input','llvm'));lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else '?','actual source/native predicate/loop/participant domains','compiled execution fact',tuple(nodes),None,detail,'mapped' if ok else 'conflict','' if ok else detail))
  if not ok:errors.append(Diagnostic('BOOLEAN_'+key.upper(),'error',detail,tuple(nodes),'blocks build/freeze/analyze'))
 try:
  validate_ir(ir);data,f=validate_sources(bundle);_,t,m,h,ll,r=data;multi=f['multi'];tiles=f['tiles'];dt={'float16':'fp16','bfloat16':'bf16'}[f['dtype']];extreme='tile_acc' if multi else 'result';native=[i for fn in ll['reachable'] for i in fn['instructions']];stage=ir.stages[0]
  check('launch_ABI',len(ir.stages)==1 and stage.role=='core' and stage.symbol==m['symbol'] and tuple(v.value for v in stage.grid)==(f['rows'],1,1) and tuple(v.value for v in stage.block)==(256,1,1) and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((v.formal,v.actual,v.position) for v in stage.bindings)==h['bindings'],'actual grid/block/core/device identity separate from public/host/workspace binding')
  actual=[(v.symbol,v.parameters,v.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in v.instructions]) for v in ir.native_functions];wanted=[(v['symbol'],v['parameters'],tuple(v['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in v['instructions']]) for v in ll['reachable']];check('native_complete',actual==wanted and ir.excluded_functions==ll['excluded_functions'],'complete target typed SSA/CFG/conditions/operands/memory and reachable/excluded helper identity retained')
  def refs(value):
   if isinstance(value,SourceRef):yield value
   elif is_dataclass(value):
    for field in fields(value):yield from refs(getattr(value,field.name))
   elif isinstance(value,(tuple,list)):
    for child in value:yield from refs(child)
  hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};check('source_hashes',all(hashes.get(v.artifact_id)==v.sha256 for v in refs(ir)),'every semantic source admitted by exact artifact hash')
  expected=expected_buffers(by,t,m);expected['shared_buf']['offset']=0;expected['workspace']={'shape':(256,),'strides':(1,),'dtype':'fp32','space':'shared','alias':None if multi else 'shared_buf','offset':8192 if multi else 0}
  for key,typ in [('predicate_input',dt),('output_flag','bool'),('workspace_peer','fp32'),('lane_identity_token','i32'),*(('exchange_value_'+str(k),'fp32') for k in range(7))]:expected[key]={'shape':(1,),'strides':(1,),'dtype':typ,'space':'private','alias':None,'offset':None}
  controls={};maths={};moves={};syncs={};exchanges={};dependencies={('private_reduce','private_reduce','serial_private_fold',1)};domains={'threads':('threads','tx',256,'root'),'input_groups':('vector','i',2,'root'),'predicate_lanes':('vector','pv',16,'root'),'local_fold':('serial','rv',16,'fold_scope')};body=[]
  if multi:domains['source_tiles']=('serial','t',8,'root');dependencies.add(('update_row_extreme','update_row_extreme','source_tile_loop',1));syncs['input_reuse_safe']='barrier';body.append('input_reuse_safe')
  def tree(key,kind,ch,domain=None,cond=None,scope='root'):controls[key]=(kind,tuple(ch),domain,cond,scope);return key
  def calc(key,expr,reads,writes,index=(C(0),),amount=1,wds=('threads',),scope='root',in_tile=True):maths[key]=(expr,tuple(reads),tuple(writes),tuple(index),amount,tuple(wds)+(('source_tiles',) if multi and in_tile else ()),scope);return key
  def mem(key,src,dst,si=(C(0),),di=(C(0),),amount=4,wds=('threads',),physical=None,in_tile=True):moves[key]=(src,dst,tuple(si),tuple(di),amount,tuple(wds)+(('source_tiles',) if multi and in_tile else ()),'root',physical);return key
  raw=next(v for v in copy_accesses(by['compile_input'].payload) if v['left'] and v['right'] and v['right']['buffer']=='x' and v['left']['buffer']=='shared_buf');load=mem('input_to_shared','x','shared_buf',amount=16,wds=('threads','input_groups'),physical=(raw['right']['offset'],raw['left']['offset']));body.append(tree('input_copy_vector','vector',(load,),'input_groups'));syncs['input_ready']='barrier';body.append('input_ready');index=E('add',E('mul',S('pv'),C(256)),S('tx'));read=mem('predicate_read','shared_buf','predicate_input',(C(0),index),amount=2,wds=('threads','predicate_lanes'));expr=E('select',E('ne',E('cast',L('predicate_input',dt),t='fp32'),C(0.,'fp32'),t='bool'),C(1.,'fp32'),C(0.,'fp32'),t='fp32');value=calc('predicate_value',expr,('predicate_input',),('bool_vals',),(S('pv'),),wds=('threads','predicate_lanes'));body.append(tree('predicate_vector','vector',(read,value),'predicate_lanes'))
  primitive,proof=predicate_spec(by,ll,f['dtype']);check('predicate_native_equivalence',proof['status']=='pass',str(proof));primitive_specs={'predicate_value':primitive};type_specs={'predicate_value':('fp32','fp32','fp32' if dt=='fp16' else 'fp32;i16','fp32'),'output_test':('bool','bool','fp32','fp32')}
  body.append(calc('initialize_tile_extreme',Expr('positive_infinity' if f['all'] else 'negative_infinity','fp32'),(),(extreme,)));fold=calc('private_reduce',E(f['operation'],L(extreme),L('bool_vals','fp32',S('rv')),t='fp32'),(extreme,'bool_vals'),(extreme,),wds=('threads','local_fold'),scope='fold_scope');body.append(tree('serial_private_fold','for',(fold,),'local_fold',scope='fold_scope'));syncs['private_ready']='barrier';body.append('private_ready')
  for k,xor in enumerate((128,64)):
   entry='workspace_entry_'+str(k);ready='workspace_ready_'+str(k);syncs[entry]=syncs[ready]='barrier';body.extend((entry,mem('workspace_store_'+str(k),extreme,'workspace',di=(S('tx'),)),ready,mem('workspace_peer_load_'+str(k),'workspace','workspace_peer',(E('bit_xor',S('tx'),C(xor)),)),calc('shared_add_'+str(k),E(f['operation'],L(extreme),L('workspace_peer'),t='fp32'),(extreme,'workspace_peer'),(extreme,))))
  for k in range(7):
   key='exchange_'+str(k);old='exchange_value_3' if k==4 else extreme;op=ExchangeOperation('bpermute' if k<2 else 'dpp',extreme,old,64,[32,16,296,260,276,78,177][k],15,{3:5,4:10}.get(k,15),False,E('bit_xor',E('mod',S('tx'),C(64)),C(32 if k==0 else 16)) if k<2 else None);exchanges[key]=(op,tuple(dict.fromkeys((old,extreme))),('exchange_value_'+str(k),));syncs[key]='shuffle';body.append(key)
   if k==3:continue
   add=calc('lane_add_'+str(k),E(f['operation'],L(extreme),L('exchange_value_'+str(k)),t='fp32'),(extreme,'exchange_value_'+str(k)),(extreme,),wds=() if not multi and k==6 else ('threads',));body.append(tree('last_add_leader','if',(add,),cond=E('eq',S('tx'),C(0),t='bool')) if not multi and k==6 else add)
  body.append('lane_identity_support')
  if multi:
   body.append(calc('update_row_extreme',E(f['operation'],L('acc'),L(extreme),t='fp32'),('acc',extreme),('acc',)));init=calc('initialize_row_extreme',C(1. if f['all'] else 0.,'fp32'),(),('acc',),in_tile=False);root=[init,tree('source_tile_loop','for',body,'source_tiles')];result='acc'
  else:root=body;result=extreme
  flag=calc('output_test',E('gt',L(result),C(.5,'fp32'),t='bool'),(result,),('output_flag',),wds=(),in_tile=False);cast=calc('output_cast',E('cast',L('output_flag','bool'),t='i8'),('output_flag',),('out_local',),wds=(),in_tile=False);store=mem('output_store','out_local','out',di=(S('bx'),),amount=1,wds=(),in_tile=False);root.append(tree('output_leader','if',(flag,cast,store),cond=E('eq',S('tx'),C(0),t='bool')));tree('thread_region','parallel',root,'threads');lane=[i for i in native if set(i['callees'])&{'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'}];check_spec(ir,expected,controls,maths,moves,syncs,domains,dependencies,exchanges,lane,1,check,primitive_specs=primitive_specs,type_specs=type_specs)
  ae=check_addresses(ir);check('address_bounds',not ae,str(ae));counts=check_counts(ir,tiles,f['all']);check('native_loop_activity',counts['status']=='pass',str(counts));resources={v.name:v for v in ir.resources};check('actual_resource',resources['dynamic_shared_memory_bytes'].fact.value==f['dynamic_shared'] and resources['dynamic_shared_memory_bytes'].fact.origin=='direct_record','actual launch shared capacity, no logical array->register guess')
  check('layer_relations',{v.id for v in ir.alignments}>={'predicate_native_lowering','boolean_loop_and_activity'},'source casts/precision and retained native opcode/loop/participant relations explicit; no double codec charge')
  if not errors:receipt=bounded(check_values,ir,f['columns'],f['all'],f['barrier_rounds']);check('actual_IR_values',receipt['status']=='pass',str(receipt))
 except Exception as ex:check('review_gap',False,type(ex).__name__+': '+str(ex))
 return EvidenceAudit('ts-c500.evidence-audit/2','partial' if errors else 'pass','independent-cooperative-boolean/1','raw source/compiled grammar, independent predicate SSA-edge/native primitive and loop counts, exact full execution specification, actual IR memory/collective values; never assembler or Builder',tuple(lines),tuple(errors),'original source domains only:256threads, FP16/BF16 input, nativeFP32 0/1 max/min, true source/native8tile phi, signedbyte output; synthetic values not originalinputs/deviceISA/FTZ/physicalcost proof')
