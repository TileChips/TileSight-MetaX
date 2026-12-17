"""Independent source->extreme IR whole execution specification and witnesses."""
from .extreme_contract import validate_sources
from .extreme_value_audit import check_values
from .extreme_native_audit import check_native_counts
from .strict_spec_audit import check_spec
from .additive_audit import C,S,E,L
from .buffer_audit import expected_buffers
from .address_audit import check_addresses
from .parsers.maca_expressions import copy_accesses
from .rich_audit import bounded
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

def audit(bundle,ir,alignment=()):
 by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});nodes={n.id:n for n in ir.nodes};lines=[];errors=[]
 def check(key,ok,detail):
  refs=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent extreme '+key,'selected core') for k in ('tir','compile_input','llvm'));lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else '?','actual source/native domains','compiled execution fact',tuple(nodes),None,detail,'mapped' if ok else 'conflict','' if ok else detail))
  if not ok:errors.append(Diagnostic('EXTREME_'+key.upper(),'error',detail,tuple(nodes),'blocks build/freeze/analyze'))
 try:
  validate_ir(ir);data,f=validate_sources(bundle);_,t,m,h,ll,r=data;multi=f['multi'];tiles=f['tiles'];minimum=f['minimum'];dt={'float16':'fp16','bfloat16':'bf16'}[f['dtype']];fragment='tile_f32' if multi else 'x_f32';extreme='tile_acc' if multi else 'acc';native=[i for fn in ll['reachable'] for i in fn['instructions']];stage=ir.stages[0]
  check('launch_ABI',len(ir.stages)==1 and stage.role=='core' and stage.symbol==m['symbol'] and tuple(v.value for v in stage.grid)==(f['rows'],1,1) and tuple(v.value for v in stage.block)==(256,1,1) and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((v.formal,v.actual,v.position) for v in stage.bindings)==h['bindings'],'actual launch/core/device/host/public identities and ordered formal/actual binding')
  actual=[(v.symbol,v.parameters,v.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in v.instructions]) for v in ir.native_functions];wanted=[(v['symbol'],v['parameters'],tuple(v['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in v['instructions']]) for v in ll['reachable']];check('native_complete',actual==wanted and ir.excluded_functions==ll['excluded_functions'],'complete selected typed target CFG/SSA/value/address/control/declaration references retained without replacing historical files')
  from dataclasses import fields,is_dataclass
  def refs(value):
   if isinstance(value,SourceRef):yield value
   elif is_dataclass(value):
    for field in fields(value):yield from refs(getattr(value,field.name))
   elif isinstance(value,(tuple,list)):
    for child in value:yield from refs(child)
  hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};check('source_hashes',all(hashes.get(v.artifact_id)==v.sha256 for v in refs(ir)),'every IR node/buffer/domain/dependency/native/launch/resource source admitted by exact hash')
  expected=expected_buffers(by,t,m);expected['shared_buf']['offset']=0;expected['workspace']={'shape':(256,),'strides':(1,),'dtype':'fp32','space':'shared','alias':None if multi else 'shared_buf','offset':8192 if multi else 0}
  for k in ['workspace_peer',*('exchange_value_'+str(i) for i in range(7)),'lane_identity_token']:expected[k]={'shape':(1,),'strides':(1,),'dtype':'i32' if k=='lane_identity_token' else 'fp32','space':'private','alias':None,'offset':None}
  controls={};maths={};moves={};syncs={};exchanges={};dependencies={('private_max','private_max','serial_private_fold',1)};domains={'threads':('threads','tx',256,'root'),'input_groups':('vector','i',2,'root'),'cast_groups':('vector','cg',2,'root'),'cast_lanes':('vector','cv',8,'root'),'local_fold':('serial','rv',16,'fold_scope')};body=[]
  if multi:domains['source_tiles']=('serial','t',8,'root');dependencies.add(('update_row_extreme','update_row_extreme','source_tile_loop',1))
  def tree(key,kind,ch,domain=None,cond=None,scope='root'):controls[key]=(kind,tuple(ch),domain,cond,scope);return key
  def calc(key,expr,reads,writes,index=(C(0),),amount=1,wds=('threads',),scope='root',in_tile=True):maths[key]=(expr,tuple(reads),tuple(writes),tuple(index),amount,tuple(wds)+(('source_tiles',) if multi and in_tile else ()),scope);return key
  def mem(key,src,dst,si=(C(0),),di=(C(0),),amount=4,wds=('threads',),physical=None,in_tile=True):moves[key]=(src,dst,tuple(si),tuple(di),amount,tuple(wds)+(('source_tiles',) if multi and in_tile else ()),'root',physical);return key
  if multi:syncs['input_reuse_safe']='barrier';body.append('input_reuse_safe')
  raw=next(v for v in copy_accesses(by['compile_input'].payload) if v['left'] and v['right'] and v['right']['buffer']=='x' and v['left']['buffer']=='shared_buf');load=mem('input_to_shared','x','shared_buf',amount=16,wds=('threads','input_groups'),physical=(raw['right']['offset'],raw['left']['offset']));body.append(tree('input_copy_vector','vector',(load,),'input_groups'));held=next(v['buffer'] for v in m['private_arrays'] if v['ctype'] in ('half_t','bfloat16_t') and 'local_cast' in v['buffer']);off=E('add',E('mul',S('cg'),C(2048)),E('mul',S('tx'),C(8)));read=mem('shared_to_held','shared_buf',held,(C(0),off),amount=16,wds=('threads','cast_groups'));cast=calc('input_cast',E('cast',L(held,dt,S('cv')),t='fp32'),(held,),(fragment,),(E('add',E('mul',S('cg'),C(8)),S('cv')),),wds=('threads','cast_groups','cast_lanes'));vec=tree('cast_lane_vector','vector',(cast,),'cast_lanes');body.append(tree('cast_group_vector','vector',(read,vec),'cast_groups'))
  if minimum:domains['negate_lanes']=('vector','nv',16,'root');neg=calc('negate_input',E('neg',L(fragment,'fp32',S('nv')),t='fp32'),(fragment,),(fragment,),(S('nv'),),wds=('threads','negate_lanes'));body.append(tree('negate_vector','vector',(neg,),'negate_lanes'))
  body.append(calc('initialize_tile_extreme',Expr('negative_infinity','fp32'),(),(extreme,)));index=E('add',E('mul',E('bit_and',S('rv'),C(1)),C(8)),E('shift_right',S('rv'),C(1)));fold=calc('private_max',E('max',L(extreme),L(fragment,'fp32',index),t='fp32'),(extreme,fragment),(extreme,),wds=('threads','local_fold'),scope='fold_scope');body.append(tree('serial_private_fold','for',(fold,),'local_fold',scope='fold_scope'));syncs['private_ready']='barrier';body.append('private_ready')
  for k,xor in enumerate((128,64)):
   entry='workspace_entry_'+str(k);ready='workspace_ready_'+str(k);syncs[entry]=syncs[ready]='barrier';body.extend((entry,mem('workspace_store_'+str(k),extreme,'workspace',di=(S('tx'),)),ready,mem('workspace_peer_load_'+str(k),'workspace','workspace_peer',(E('bit_xor',S('tx'),C(xor)),)),calc('shared_add_'+str(k),E('max',L(extreme),L('workspace_peer'),t='fp32'),(extreme,'workspace_peer'),(extreme,))))
  for k in range(7):
   key='exchange_'+str(k);old='exchange_value_3' if k==4 else extreme;op=ExchangeOperation('bpermute' if k<2 else 'dpp',extreme,old,64,[32,16,296,260,276,78,177][k],15,{3:5,4:10}.get(k,15),False,E('bit_xor',E('mod',S('tx'),C(64)),C(32 if k==0 else 16)) if k<2 else None);exchanges[key]=(op,tuple(dict.fromkeys((old,extreme))),('exchange_value_'+str(k),));syncs[key]='shuffle';body.append(key)
   if k==3:continue
   add=calc('lane_add_'+str(k),E('max',L(extreme),L('exchange_value_'+str(k)),t='fp32'),(extreme,'exchange_value_'+str(k)),(extreme,),wds=() if k==6 else ('threads',));body.append(tree('last_add_leader','if',(add,),cond=E('eq',S('tx'),C(0),t='bool')) if k==6 else add)
  body.append('lane_identity_support');tail=[]
  if minimum:tail.append(calc('restore_minimum',E('neg',L(extreme),t='fp32'),(extreme,),(extreme,),wds=()))
  if multi:tail.append(calc('update_row_extreme',E('min' if minimum else 'max',L('acc'),L(extreme),t='fp32'),('acc',extreme),('acc',),wds=()))
  if tail:body.append(tree('tile_result_leader','if',tail,cond=E('eq',S('tx'),C(0),t='bool')))
  if multi:
   init=calc('initialize_row_extreme',Expr('positive_infinity' if minimum else 'negative_infinity','fp32'),(),('acc',),wds=(),in_tile=False);root=[tree('initialize_row_leader','if',(init,),cond=E('eq',S('tx'),C(0),t='bool')),tree('source_tile_loop','for',body,'source_tiles')]
  else:root=body
  cast=calc('output_cast',E('cast',L('acc'),t=dt),('acc',),('out_local',),wds=(),in_tile=False);store=mem('output_store','out_local','out',di=(S('bx'),),amount=2,wds=(),in_tile=False);root.append(tree('output_leader','if',(cast,store),cond=E('eq',S('tx'),C(0),t='bool')));tree('thread_region','parallel',root,'threads');lane=[i for i in native if set(i['callees'])&{'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'}];check_spec(ir,expected,controls,maths,moves,syncs,domains,dependencies,exchanges,lane,tiles,check)
  ae=check_addresses(ir);check('address_bounds',not ae,str(ae));counts=check_native_counts(ir,tiles,minimum);check('native_normalization',counts['status']=='pass',str(counts));resources={v.name:v for v in ir.resources};check('actual_resources',resources['dynamic_shared_memory_bytes'].fact.value==f['dynamic_shared'] and resources['dynamic_shared_memory_bytes'].fact.origin=='direct_record','actual host launch shared capacity distinct from logical private allocations')
  check('cross_layer_relation',any(v.id=='source_native_unroll_and_liveness' and v.relation=='multi_source_normalization' for v in ir.alignments),'source tile/private carry and target unroll/late leader value activity are related explicitly; complete native CFG retained, serial official projection not physical schedule proof')
  # Every native unrolled source site is represented in the canonical node.
  calls=[i for i in native if set(i['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}];check('all_exchange_sites',all({str(calls[t*7+k]['line']) for t in range(tiles)}<={v.locator for v in nodes['exchange_'+str(k)].sources if v.artifact_id=='llvm'} for k in range(7)),'all7or56native exchange source sites associated without charging8times twice')
  if not errors:receipt=bounded(check_values,ir,f['columns'],minimum,f['native_barriers']);check('actual_IR_values',receipt['status']=='pass',str(receipt))
 except Exception as ex:check('review_gap',False,type(ex).__name__+': '+str(ex))
 return EvidenceAudit('ts-c500.evidence-audit/2','partial' if errors else 'pass','independent-cooperative-extreme/1','full raw source/typed native closure and independently authored exact execution specification plus actual IR byte-memory/collective values; no assembler or Builder',tuple(lines),tuple(errors),'original256thread FP16/BF16max/min1or8source4096tiles; native maxnum NaN behavior, min negations, all carries/counts/collectives explicit; source-level serial canonical scheduling with full native CFG/unroll relation, not final physical timing or deleted original inputs')
