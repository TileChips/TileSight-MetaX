"""Independent raw compilation->additive IR audit; never calls extractor/Builder.

Every buffer, source control/phase, operation/operand/port/address, multiplicity,
collective and native record is checked before actual candidate IR is executed.
Schema validity alone and registered graph identity alone are insufficient.
"""
import math
from .additive_contract import validate_sources
from .buffer_audit import expected_buffers
from .address_audit import check_addresses
from .parsers.maca_expressions import copy_accesses
from .rich_audit import bounded,require_work
from .additive_value_audit import check_values
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

def C(v,t='i64'):return Expr('const',t,value=v)
def S(v,t='i64'):return Expr('symbol',t,symbol=v)
def E(op,*xs,t='i64'):return Expr(op,t,tuple(xs))
def L(b,t='fp32',*ix):return Expr('load',t,tuple(ix) or (C(0),),buffer=b)
SIZE={'fp16':2,'bf16':2,'fp32':4,'i32':4,'i64':8,'bool':1}
def audit(bundle,ir,alignment=()):
 by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});nodes={n.id:n for n in ir.nodes};bufs={b.id:b for b in ir.buffers};ds={d.id:d for d in ir.domains};lines=[];errors=[]
 def check(key,ok,detail):
  refs=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent additive '+key,'selected core') for k in ('tir','compile_input','llvm'));lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else '?','actual source and selected compiled execution','source/compiled fact',tuple(nodes),None,detail,'mapped' if ok else 'conflict','' if ok else detail))
  if not ok:errors.append(Diagnostic('ADDITIVE_'+key.upper(),'error',detail,tuple(nodes),'blocks build/freeze/analyze'))
 try:
  validate_ir(ir);data,f=validate_sources(bundle);_,t,m,h,ll,r=data;slots=f['slots'];dt={'float16':'fp16','bfloat16':'bf16'}[f['dtype']];acc='red' if slots else 'acc';rounded='rounded_output' if slots else 'out_local';native=[i for fn in ll['reachable'] for i in fn['instructions']];stage=ir.stages[0]
  check('launch_ABI',len(ir.stages)==1 and stage.role=='core' and stage.symbol==m['symbol'] and tuple(v.value for v in stage.grid)==(f['rows'],1,1) and tuple(v.value for v in stage.block)==(256,1,1) and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((v.formal,v.actual,v.position) for v in stage.bindings)==h['bindings'],'actual launch and independent device/core/public/host binding identity')
  actual=[(v.symbol,v.parameters,v.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in v.instructions]) for v in ir.native_functions];want=[(v['symbol'],v['parameters'],tuple(v['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in v['instructions']]) for v in ll['reachable']];check('native_complete',actual==want and ir.excluded_functions==ll['excluded_functions'],'complete selected target typed SSA, operands/CFG/conditions/memory and reachability exclusions preserved')
  hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};check('source_identity',all(hashes.get(v.artifact_id)==v.sha256 for n in ir.nodes for v in n.sources),'every node refers to admitted source hash')
  expected=expected_buffers(by,t,m)
  def buf(k,dt,n=1,space='private',alias=None,offset=None):expected[k]={'shape':(n,),'strides':(1,),'dtype':dt,'space':space,'alias':alias,'offset':offset}
  buf('workspace','fp32',256,'shared',None if slots else 'shared_buf',0);buf('workspace_peer','fp32');buf('lane_identity_token','i32')
  for k in range(7):buf('exchange_value_'+str(k),'fp32')
  if slots:buf('converted','fp32',8);buf(rounded,dt)
  bad=[]
  for key,b in expected.items():
   a=bufs.get(key)
   if a is None:
    if not b.get('optional_source_temporary'):bad.append(key+':missing')
    continue
   ident='public_input' if key=='x' else 'public_output' if key=='out' else 'workspace';offset=0 if key=='shared_buf' else b['offset'];actual_offset=a.byte_offset.value if a.byte_offset else None
   if (tuple(v.value for v in a.shape),tuple(v.value for v in a.strides),a.storage_dtype,a.space,a.identity,a.alias_of,a.scope,actual_offset)!=(tuple(b['shape']),tuple(b['strides']),b['dtype'],b['space'],ident,b['alias'],'root',offset):bad.append(key+':shape/stride/type/space/identity/alias/offset/scope')
  if set(bufs)-set(expected):bad.append('unproven allocations '+str(set(bufs)-set(expected)))
  check('all_buffers',not bad,'all public/private/shared physical buffer facts independently matched '+repr(bad));ae=check_addresses(ir);check('address_bounds',not ae,str(ae))
  # Independently authored execution specification from raw source algorithm.
  controls={};maths={};moves={};syncs={};domains={'threads':('threads','tx',256,'root'),'local_fold':('serial','rv',8 if slots else 16,'fold_scope')};root=[];deps=set()
  def tree(k,kind,children,domain=None,condition=None,scope='root'):controls[k]=(kind,tuple(children),domain,condition,scope);return k
  def calc(k,expr,reads,writes,index=(C(0),),amount=1,work_ds=('threads',),scope='root'):maths[k]=(expr,tuple(reads),tuple(writes),tuple(index),amount,tuple(work_ds),scope);return k
  def mem(k,src,dst,si=(C(0),),di=(C(0),),amount=4,work_ds=('threads',),scope='root',physical=None):moves[k]=(src,dst,tuple(si),tuple(di),amount,tuple(work_ds),scope,physical);return k
  if slots:
   held=next(v['buffer'] for v in m['private_arrays'] if v['ctype'] in ('half_t','bfloat16_t'));domains.update(slots=('vector','slot',8,'root'),input_tiles=('serial','k',16,'input_scope'))
   init=calc('initialize_slots',C(0.,'fp32'),(),('acc',),(S('slot'),),work_ds=('threads','slots'));root.append(tree('initialize_slot_vector','vector',(init,),'slots'))
   load=mem('next_input_tile','x',held,(S('bx'),E('add',E('mul',S('k'),C(2048)),E('mul',S('tx'),C(8)))),amount=16,work_ds=('threads','input_tiles'),scope='input_scope')
   cast=calc('input_cast',E('cast',L(held,dt,S('slot')),t='fp32'),(held,),('converted',),(S('slot'),),work_ds=('threads','slots','input_tiles'),scope='input_scope')
   add=calc('slot_add',E('add',L('acc','fp32',S('slot')),L('converted','fp32',S('slot')),t='fp32'),('acc','converted'),('acc',),(S('slot'),),work_ds=('threads','slots','input_tiles'),scope='input_scope');vec=tree('input_slot_vector','vector',(cast,add),'slots',scope='input_scope');root.append(tree('serial_input_tiles','for',(load,vec),'input_tiles',scope='input_scope'));deps.add(('slot_add','slot_add','serial_input_tiles',1));fold_source='acc';fold_acc='lane';index=S('rv')
  else:
   held=next(v['buffer'] for v in m['private_arrays'] if v['ctype'] in ('half_t','bfloat16_t') and 'local_cast' in v['buffer']);domains.update(input_groups=('vector','i',2,'root'),cast_groups=('vector','cg',2,'root'),cast_lanes=('vector','cv',8,'root'));raw=next(v for v in copy_accesses(by['compile_input'].payload) if v['right'] and v['left'] and v['right']['buffer']=='x' and v['left']['buffer']=='shared_buf')
   load=mem('input_to_shared','x','shared_buf',amount=16,work_ds=('threads','input_groups'),physical=(raw['right']['offset'],raw['left']['offset']));root.append(tree('input_copy_vector','vector',(load,),'input_groups'));off=E('add',E('mul',S('cg'),C(2048)),E('mul',S('tx'),C(8)));read=mem('shared_to_held','shared_buf',held,(C(0),off),amount=16,work_ds=('threads','cast_groups'));cast=calc('shared_input_cast',E('cast',L(held,dt,S('cv')),t='fp32'),(held,),('x_f32',),(E('add',E('mul',S('cg'),C(8)),S('cv')),),work_ds=('threads','cast_groups','cast_lanes'));v=tree('cast_lane_vector','vector',(cast,),'cast_lanes');root.append(tree('cast_group_vector','vector',(read,v),'cast_groups'));fold_source='x_f32';fold_acc='acc';index=E('add',E('mul',E('bit_and',S('rv'),C(1)),C(8)),E('shift_right',S('rv'),C(1)))
  root.append(calc('initialize_local_fold',C(0.,'fp32'),(),(fold_acc,)));fold=calc('private_add',E('add',L(fold_acc),L(fold_source,'fp32',index),t='fp32'),(fold_acc,fold_source),(fold_acc,),work_ds=('threads','local_fold'),scope='fold_scope');root.append(tree('serial_private_fold','for',(fold,),'local_fold',scope='fold_scope'));deps.add(('private_add','private_add','serial_private_fold',1))
  if slots:root.extend((calc('initialize_red',C(0.,'fp32'),(),('red',)),calc('lane_to_red',E('add',L('red'),L('lane'),t='fp32'),('red','lane'),('red',))))
  else:syncs['private_ready']='barrier';root.append('private_ready')
  for k,xor in enumerate((128,64)):
   entry='workspace_entry_'+str(k);ready='workspace_ready_'+str(k);syncs[entry]=syncs[ready]='barrier';root.extend((entry,mem('workspace_store_'+str(k),acc,'workspace',di=(S('tx'),)),ready,mem('workspace_peer_load_'+str(k),'workspace','workspace_peer',(E('bit_xor',S('tx'),C(xor)),)),calc('shared_add_'+str(k),E('add',L(acc),L('workspace_peer'),t='fp32'),(acc,'workspace_peer'),(acc,))))
  for k in range(7):
   syncs['exchange_'+str(k)]='shuffle';root.append('exchange_'+str(k))
   if k==3:continue
   math_id=calc('lane_add_'+str(k),E('add',L(acc),L('exchange_value_'+str(k)),t='fp32'),(acc,'exchange_value_'+str(k)),(acc,),work_ds=() if not slots and k==6 else ('threads',));root.append(tree('last_add_leader','if',(math_id,),condition=E('eq',S('tx'),C(0),t='bool')) if not slots and k==6 else math_id)
  root.append('lane_identity_support');tail=[];active=('threads',) if slots else ()
  if f['mean']:tail.append(calc('mean_scale',E('mul',L(acc),C(1./f['columns'],'fp32'),t='fp32'),(acc,),(acc,),work_ds=active))
  tail.append(calc('output_cast',E('cast',L(acc),t=dt),(acc,),(rounded,),work_ds=active));tail.append(mem('output_store',rounded,'out',di=(S('bx'),),amount=2,work_ds=active))
  if slots:root.extend(tail)
  else:root.append(tree('output_leader','if',tail,condition=E('eq',S('tx'),C(0),t='bool')))
  tree('thread_region','parallel',root,'threads')
  check('control_tree',set(nodes)==set(controls)|set(maths)|set(moves)|set(syncs)|{'lane_identity_support'} and stage.roots==('thread_region',) and all((nodes[k].kind,nodes[k].children,nodes[k].domain,nodes[k].condition,nodes[k].scope)==v for k,v in controls.items()) and all(not n.children and n.domain is None and n.condition is None for n in ir.nodes if n.id not in controls),'closed source/native execution node inventory and exact ordered control/parallel/vector/serial tree; no hidden Compute')
  check('domains',set(ds)==set(domains) and all((d.kind,d.iterator,d.extent,d.scope,d.active)==(v[0],v[1],C(v[2]),v[3],None) for k,v in domains.items() for d in (ds[k],)),'serial input/private fold versus vector slots/groups versus256threads separated exactly once')
  check('dependencies',{(d.source,d.target,d.loop,d.distance) for d in ir.dependencies if d.kind=='carry'}==deps,'real source slot/serial private FP32 carry graph and distances')
  def addr(buf,ix,flat=None):
   b=expected[buf]
   if flat is not None:ix=(flat,) if len(b['shape'])==1 else (E('floordiv',flat,C(b['shape'][1])),E('mod',flat,C(b['shape'][1])));offset=E('mul',flat,C(SIZE[b['dtype']]))
   else:
    offset=C(0)
    for i,stride in zip(ix,b['strides']):offset=E('add',offset,E('mul',i,C(stride)))
    offset=E('mul',offset,C(SIZE[b['dtype']]))
   return Address(buf,tuple(ix),offset,C(True,'bool'),b['space'])
  bad=[];work={}
  for key,(expr,reads,writes,index,amount,wds,scope) in maths.items():
   n=nodes[key];dest=addr(writes[0],index);typ=n.types
   if n.kind!='math' or n.expression!=expr or n.buffer_reads!=reads or n.buffer_writes!=writes or n.destination_address!=dest or n.address is not None or n.scope!=scope or typ is None or (typ.mathematical,typ.storage,typ.execution_work,typ.program_pricing)!=(expr.dtype,expected[writes[0]]['dtype'],expr.dtype,'fp32'):bad.append(key)
   work[key]=(amount,'scalar_evaluations',wds)
  check('maths',not bad,'every math operation, operand edge, precision, result buffer/index/scope and pricing '+repr(bad));bad=[]
  for key,(src,dst,si,di,amount,wds,scope,physical) in moves.items():
   n=nodes[key];sa=addr(src,si,physical[0] if physical else None);da=addr(dst,di,physical[1] if physical else None)
   if n.kind!=('write' if dst=='out' else 'read') or n.buffer_reads!=(src,) or n.buffer_writes!=(dst,) or n.address!=sa or n.destination_address!=da or n.expression is not None or n.scope!=scope:bad.append(key)
   work[key]=(amount,'bytes',wds)
  check('memory_paths',not bad,'every actual global/shared/private copy and typed view/byte offset/mask/space matched independently '+repr(bad));bad=[]
  calls=[v for v in native if set(v['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}]
  for k in range(7):
   n=nodes['exchange_'+str(k)];old='exchange_value_3' if k==4 else acc;op=ExchangeOperation('bpermute' if k<2 else 'dpp',acc,old,64,[32,16,296,260,276,78,177][k],15,{3:5,4:10}.get(k,15),False,E('bit_xor',E('mod',S('tx'),C(64)),C(32 if k==0 else 16)) if k<2 else None)
   if n.exchange!=op or n.buffer_reads!=tuple(dict.fromkeys((old,acc))) or n.buffer_writes!=('exchange_value_'+str(k),) or n.kind!='sync':bad.append('exchange_'+str(k))
  for key,kind in syncs.items():
   n=nodes[key]
   if not n.sync or n.sync.kind!=kind or n.sync.participants!=('threads',) or n.scope!='root' or n.expression is not None or n.address is not None or n.destination_address is not None or (kind=='barrier' and (n.buffer_reads or n.buffer_writes)):bad.append(key)
   work[key]=(1,'exchange_rounds' if kind=='shuffle' else 'barrier_rounds',())
  check('collectives',len(calls)==7 and not bad,'exact XOR128/64 shared phases, seven complete target64lane value/old/mask/control operations and4/5CTA collective rounds '+repr(bad))
  lane=[v for v in native if set(v['callees'])&{'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'}];node=nodes['lane_identity_support'];support=node.native_support;check('native_lane_support',node.kind=='macro' and node.buffer_writes==('lane_identity_token',) and node.buffer_reads==() and support is not None and support.kind=='lane_identity' and support.instruction_ids==tuple(v['id'] for v in lane) and support.nominal_work==len(lane),'retained lane-id helper sites distinct from exchange rounds');work[node.id]=(len(lane),'scalar_evaluations',('threads',))
  check('all_work',require_work(nodes,work) and {n.id for n in ir.nodes if n.work}==set(work) and not any(n.primitive_work for n in ir.nodes),'all unique scalar/vector/serial/participant work, positive codec/lane proxies; no extra cost owner or trip-factor duplication')
  for n in ir.nodes:
   if n.work and not isinstance(n.work.actual_executions,Unknown):check('actual_count_'+n.id,n.work.actual_executions==C(math.prod(ds[k].extent.value for k in n.work.domains)),'known execution count derives from separate declared domains exactly once')
  resources={v.name:v for v in ir.resources};check('resources',resources['dynamic_shared_memory_bytes'].fact.value==f['dynamic_shared'] and resources['dynamic_shared_memory_bytes'].fact.origin=='direct_record','recorded actual shared launch capacity, logical private arrays not physical register allocation')
  if f['mean']:check('normalization',any(v.id=='mean_division_lowered' and v.relation=='proved_optimization' and 'mean_scale' in v.nodes for v in ir.alignments),'source division/native exact reciprocal multiplication mapping retained')
  if not slots:check('dead_leader_values',any(v.id=='dead_nonleader_final_values' and v.relation=='eliminated' for v in ir.alignments),'native tx0-only final values explained, source metadata not charged per dead nonleader')
  from .additive_native_audit import check_native_counts
  native_counts=check_native_counts(ir,f['columns'],slots,f['mean']);check('native_count_normalization',native_counts['status']=='pass',str(native_counts))
  if not errors:receipt=bounded(check_values,ir,f['columns'],f['mean'],f['native_barriers']);check('actual_IR_values',receipt['status']=='pass',str(receipt))
 except Exception as ex:check('review_gap',False,type(ex).__name__+': '+str(ex))
 return EvidenceAudit('ts-c500.evidence-audit/2','partial' if errors else 'pass','independent-cooperative-additive/1','raw complete source/compiled contract; independently authored full buffer/tree/math/memory/domain/unit spec and actual IR byte-memory execution; never IR generator or Builder',tuple(lines),tuple(errors),'only original registered256thread FP16/BF16 staged4096/slot32768 sum/mean domains; bounded exact synthetic values, no deleted input/finalISA/FTZ/physicalcost proof')
