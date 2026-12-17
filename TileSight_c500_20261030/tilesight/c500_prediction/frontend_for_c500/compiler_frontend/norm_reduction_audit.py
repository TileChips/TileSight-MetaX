"""Independent raw compilation->row norm IR specification and native accounting.

Does not import an IR assembler or Builder. Full macros only qualify source;
all candidate execution operands/tree/memory/threads/carries/work are checked.
"""
from dataclasses import fields,is_dataclass
import re,math
from .norm_reduction_contract import validate_sources
from .boolean_buffer_audit import expected_buffers
from .strict_spec_audit import check_spec
from .additive_audit import C,S,E,L
from .address_audit import check_addresses
from .rich_audit import bounded
from .closed_sqrt import match_helpers
from .native_loop_domains import prove_loop_domains
from .value_work_audit import check_native_work
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

def check_values(ir,columns,l2,barriers):
 from .cpu_memory_audit import Execution,quantize
 dt=next(b.storage_dtype for b in ir.buffers if b.id=='x');od=next(b.storage_dtype for b in ir.buffers if b.id=='out');records=[]
 for label,fn in (('signed_quarters',lambda i:((i*7)%9-4)/4),('late_tile',lambda i:2. if i==columns-7 else -.5 if i%1024==13 else 0.)):
  run=Execution(ir,{'x':fn}).run();data=[quantize(fn(i),dt) for i in range(columns)];total=sum(v*v if l2 else abs(v) for v in data);want=quantize(math.sqrt(total) if l2 else total,od);got=run.mem.read('out',(0,),{'tx':0})
  if got!=want or run.barriers!=barriers or run.exchanges!=7*(columns//4096):raise ValueError('actual IR value/path/count mismatch '+repr((label,got,want,run.barriers,barriers,run.exchanges)))
  if any(k[0]=='x' for k in run.mem.cells):raise ValueError('IR modified public input')
  records.append({'sample':label,'value':got,'independent':want,'threads':ir.stages[0].block[0].value,'elements':columns,'barriers':run.barriers,'exchanges':run.exchanges})
 return {'status':'pass','samples':records,'scope':'actual candidate IR, all original row elements/threads/tile/fold carries and native permutations, synthetic binary fraction data; not original input/deviceISA/FTZ/physicalcost proof'}

def check_native(ir,f):
 fn=ir.native_functions[0];p=prove_loop_domains(fn)
 if p.diagnostics or p.loops:raise ValueError('qualified norm native is full unroll; unexpected or unproved native loop')
 defs={i.result:i for i in fn.instructions if i.result};tx={i.result for i in fn.instructions if 'llvm.mxc.thread.id.x' in i.callees};edges={b:set() for b in fn.blocks};branches=[]
 for i in fn.instructions:
  edges[i.block].update(i.successors)
  if i.opcode=='br' and len(i.successors)==2:
   m=re.fullmatch(r'br i1 %([\w.$-]+), label %[\w.$-]+, label %[\w.$-]+',i.expression_syntax.split(' = ',1)[-1])
   if m and m[1] in defs:
    c=re.fullmatch(r'icmp eq i32 %([\w.$-]+), 0',defs[m[1]].expression_syntax.split(' = ',1)[-1])
    if c and c[1] in tx:branches.append(i)
 if len(branches)!=1:raise ValueError('unique native tx0 output/row state not proved')
 branch=branches[0]
 def reach(skip=None):
  seen=set();todo=[fn.blocks[0]]
  while todo:
   b=todo.pop()
   if b in seen:continue
   seen.add(b);todo.extend(v for v in edges[b] if (b,v)!=skip)
  return seen
 leader=reach()-reach((branch.block,branch.successors[0]));nt=f['threads'];tiles=f['tiles'];width=f['width'];adds=sum((1 if i.block in leader else nt) for i in fn.instructions if i.opcode=='fadd');expected=((width-1)+(1 if nt==128 else 2)+5)*nt*tiles+(2 if f['multi'] or not f['l2'] else 1)*tiles
 if adds!=expected:raise ValueError('native active FADD count mismatch '+str((adds,expected)))
 bars=sum('llvm.mxc.barrier' in i.callees for i in fn.instructions);exchanges=sum(bool(set(i.callees)&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}) for i in fn.instructions);wantbar=((2 if nt==128 else 4)+int(f['multi']))*tiles
 if bars!=wantbar or exchanges!=7*tiles:raise ValueError('native source-unroll/collective domain conflict')
 if f['l2']:
  muls=[i for i in fn.instructions if i.opcode=='fmul'];outside=sum(nt for i in muls if i.block not in leader)
  if outside!=4096*tiles:raise ValueError('native unique input square count/CSE conflict')
 else:
  fabs=[i for i in fn.instructions if 'llvm.fabs.f32' in i.callees]
  if len(fabs)*nt!=4096*tiles or any(i.block in leader for i in fabs):raise ValueError('native input absolute-value activity conflict')
 return {'status':'pass','active_FADD_perCTA':adds,'barrier_rounds':bars,'exchange_rounds':exchanges,'leader_blocks':sorted(leader),'source_tiles':tiles,'scope':'native fullunroll/CFG/tx0 dominance checked, no lane/barrier multiplier or zero-seed FADD doublecharge'}

def audit(bundle,ir,alignment=()):
 by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});nodes={n.id:n for n in ir.nodes};lines=[];errors=[]
 def check(key,ok,detail):
  refs=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent norm '+key,'selected core') for k in ('tir','compile_input','llvm'));lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else '?','raw source/native execution','compiled fact',tuple(nodes),None,detail,'mapped' if ok else 'conflict','' if ok else detail))
  if not ok:errors.append(Diagnostic('NORM_REDUCTION_'+key.upper(),'error',detail,tuple(nodes),'blocks build/freeze/analyze'))
 try:
  validate_ir(ir);data,f=validate_sources(bundle);_,t,m,h,ll,r=data;multi=f['multi'];tiles=f['tiles'];nt=f['threads'];width=f['width'];ng=f['groups'];dt={'float16':'fp16','bfloat16':'bf16'}[f['dtype']];acc='tile_acc' if multi or not f['l2'] else 'acc';native=[i for fn in ll['reachable'] for i in fn['instructions']];stage=ir.stages[0]
  check('launch_ABI',len(ir.stages)==1 and stage.role=='core' and stage.symbol==m['symbol'] and tuple(v.value for v in stage.grid)==(f['rows'],1,1) and tuple(v.value for v in stage.block)==(nt,1,1) and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((v.formal,v.actual,v.position) for v in stage.bindings)==h['bindings'],'actual public/host/device/core binding identity')
  actual=[(v.symbol,v.parameters,v.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in v.instructions]) for v in ir.native_functions];want=[(v['symbol'],v['parameters'],tuple(v['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in v['instructions']]) for v in ll['reachable']];check('native_complete',actual==want and ir.excluded_functions==ll['excluded_functions'],'complete target typed operands/CFG/loop/conditions/memory/helper closure')
  def refs(v):
   if isinstance(v,SourceRef):yield v
   elif is_dataclass(v):
    for field in fields(v):yield from refs(getattr(v,field.name))
   elif isinstance(v,(tuple,list)):
    for z in v:yield from refs(z)
  hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};check('source_hashes',all(hashes.get(v.artifact_id)==v.sha256 for v in refs(ir)),'every semantic source field bound to admitted hash')
  expected=expected_buffers(by,t,m);expected['workspace']={'shape':(nt,),'strides':(1,),'dtype':'fp32','space':'shared','alias':None,'offset':0}
  held=next(v['buffer'] for v in m['private_arrays'] if v['ctype'] in ('half_t','bfloat16_t') and 'local_cast' in v['buffer'])
  for key,typ,n in [(held,dt,8),('converted','fp32',8),('workspace_peer','fp32',1),('lane_identity_token','i32',1),*(('exchange_value_'+str(k),'fp32',1) for k in range(7))]:expected[key]={'shape':(n,),'strides':(1,),'dtype':typ,'space':'private','alias':None,'offset':None}
  controls={};maths={};moves={};syncs={};exchanges={};deps={('private_add','private_add','serial_private_fold',1)};domains={'threads':('threads','tx',nt,'root'),'input_groups':('vector','ig',ng,'root'),'cast_lanes':('vector','cv',8,'root'),'local_fold':('serial','rv',width-1,'fold_scope')};body=[];root=[]
  if multi:domains['source_tiles']=('serial','t',8,'root');deps.add(('update_row_sum','update_row_sum','source_tile_loop',1))
  def tree(key,kind,ch,domain=None,cond=None,scope='root'):controls[key]=(kind,tuple(ch),domain,cond,scope);return key
  def calc(key,expr,reads,writes,index=(C(0),),amount=1,wds=('threads',),scope='root',tile=True):maths[key]=(expr,tuple(reads),tuple(writes),tuple(index),amount,tuple(wds)+(('source_tiles',) if multi and tile else ()),scope);return key
  def mem(key,src,dst,si=(C(0),),di=(C(0),),amount=4,wds=('threads',),tile=True):moves[key]=(src,dst,tuple(si),tuple(di),amount,tuple(wds)+(('source_tiles',) if multi and tile else ()),'root',None);return key
  column=E('add',E('add',E('mul',S('t'),C(4096)) if multi else C(0),E('mul',S('ig'),C(nt*8))),E('mul',S('tx'),C(8)));read=mem('input_to_held','x',held,(S('bx'),column),amount=16,wds=('threads','input_groups'));cast=calc('input_cast',E('cast',L(held,dt,S('cv')),t='fp32'),(held,),('converted',),(S('cv'),),wds=('threads','input_groups','cast_lanes'));value=L('converted','fp32',S('cv'));point=calc('pointwise_work',E('mul',value,value,t='fp32') if f['l2'] else E('abs',value,t='fp32'),('converted',),('work',),(E('add',E('mul',S('ig'),C(8)),S('cv')),),wds=('threads','input_groups','cast_lanes'));body.append(tree('input_group_vector','vector',(read,tree('input_lane_vector','vector',(cast,point),'cast_lanes')),'input_groups'));body.append(calc('seed_fold',L('work','fp32',C(0)),('work',),(acc,)));j=E('add',S('rv'),C(1));index=E('add',E('mul',E('bit_and',j,C(ng-1)),C(8)),E('shift_right',j,C(int(math.log2(ng)))));fold=calc('private_add',E('add',L(acc),L('work','fp32',index),t='fp32'),(acc,'work'),(acc,),wds=('threads','local_fold'),scope='fold_scope');body.append(tree('serial_private_fold','for',(fold,),'local_fold',scope='fold_scope'))
  if multi:syncs['workspace_reuse_safe']='barrier';body.append('workspace_reuse_safe')
  for k,xor in enumerate((128,64) if nt==256 else (64,)):
   entry='workspace_entry_'+str(k);ready='workspace_ready_'+str(k);syncs[entry]=syncs[ready]='barrier';body.extend((entry,mem('workspace_store_'+str(k),acc,'workspace',di=(S('tx'),)),ready,mem('workspace_peer_load_'+str(k),'workspace','workspace_peer',(E('bit_xor',S('tx'),C(xor)),)),calc('shared_add_'+str(k),E('add',L(acc),L('workspace_peer'),t='fp32'),(acc,'workspace_peer'),(acc,))))
  for k in range(7):
   key='exchange_'+str(k);old='exchange_value_3' if k==4 else acc;op=ExchangeOperation('bpermute' if k<2 else 'dpp',acc,old,64,[32,16,296,260,276,78,177][k],15,{3:5,4:10}.get(k,15),False,E('bit_xor',E('mod',S('tx'),C(64)),C(32 if k==0 else 16)) if k<2 else None);exchanges[key]=(op,tuple(dict.fromkeys((old,acc))),('exchange_value_'+str(k),));syncs[key]='shuffle';body.append(key)
   if k==3:continue
   add=calc('lane_add_'+str(k),E('add',L(acc),L('exchange_value_'+str(k)),t='fp32'),(acc,'exchange_value_'+str(k)),(acc,),wds=() if k==6 else ('threads',));body.append(tree('last_add_leader','if',(add,),cond=E('eq',S('tx'),C(0),t='bool')) if k==6 else add)
  body.append('lane_identity_support')
  if multi or not f['l2']:
   step=calc('update_row_sum',E('add',L('acc'),L(acc),t='fp32'),('acc',acc),('acc',),wds=());body.append(tree('row_leader','if',(step,),cond=E('eq',S('tx'),C(0),t='bool')))
  if multi or not f['l2']:root.append(calc('initialize_row',C(0.,'fp32'),(),('acc',),tile=False))
  root.append(tree('source_tile_loop','for',body,'source_tiles')) if multi else root.extend(body)
  tail=[];primitive={}
  if f['l2']:
   sq=calc('output_sqrt',E('sqrt',L('acc'),t='fp32'),('acc',),('acc',),wds=(),tile=False);tail.append(sq);matches=match_helpers(ll['reachable'][0]);check('public_sqrt_macro',len(matches)==1,'same-version complete21value publicsqrtf DAG and unique escape, never kindof608 standalone semantics');covered=set(matches[0]['covered_ssa']);fn=ll['reachable'][0];sub={**fn,'instructions':[i for i in fn['instructions'] if i['result'] in covered]};node=nodes[sq];check('sqrt_native_work',check_native_work(by,{**ll,'reachable':[sub]},node,1)['status']=='pass','independent publicsqrt native work bijection/types/engine/count; no source sqrt secondcharge');primitive[sq]=node.primitive_work
  tail.append(calc('output_cast',E('cast',L('acc'),t=dt) if f['l2'] else L('acc'),('acc',),('out_local',),wds=(),tile=False));tail.append(mem('output_store','out_local','out',di=(S('bx'),),amount=2 if f['l2'] else 4,wds=(),tile=False));root.append(tree('output_leader','if',tail,cond=E('eq',S('tx'),C(0),t='bool')));tree('thread_region','parallel',root,'threads');lane=[i for i in native if set(i['callees'])&{'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'}];check_spec(ir,expected,controls,maths,moves,syncs,domains,deps,exchanges,lane,tiles,check,primitive_specs=primitive)
  callsites=[i for i in native if set(i['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}]
  check('unroll_evidence_coverage',len(callsites)==7*tiles and all(tuple(sorted((v.locator for v in nodes['exchange_'+str(k)].sources if v.artifact_id==by['llvm'].id),key=int))==tuple(sorted((str(callsites[j*7+k]['line']) for j in range(tiles)),key=int)) for k in range(7)),'each canonical exchange maps every native unrolled source call exactly once, not one arbitrary source site')
  ae=check_addresses(ir);check('address_bounds',not ae,str(ae));native_counts=check_native(ir,f);check('native_counts',native_counts['status']=='pass',str(native_counts));resources={v.name:v for v in ir.resources};check('actual_resource',resources['dynamic_shared_memory_bytes'].fact.value==f['dynamic_shared'] and resources['dynamic_shared_memory_bytes'].fact.origin=='direct_record','actual shared resource source, no logicalprivate/register guess');check('layer_relations',{v.id for v in ir.alignments}>={'fold_zero_seed_eliminated','norm_unroll_and_leader'},'source seed elimination and canonical schedule/codec projection explicit')
  if not errors:out=bounded(check_values,ir,f['columns'],f['l2'],native_counts['barrier_rounds']);check('actual_IR_values',out['status']=='pass',str(out))
 except Exception as ex:check('review_gap',False,type(ex).__name__+': '+str(ex))
 return EvidenceAudit('ts-c500.evidence-audit/2','partial' if errors else 'pass','independent-cooperative-norm-reduction/1','full raw compilation contract plus independent buffer/math/typedbyte/orderedtree/domain/carry/collective specification, native tx0/fullunroll counts and actual candidate IR values; never assembler or Builder',tuple(lines),tuple(errors),'original128thread L1 FP32output/256thread L2 FP16BF16output, full source/native registered domain; synthetic binary fractions not deletedinputs/deviceISA/FTZ/physicalcost certification')
