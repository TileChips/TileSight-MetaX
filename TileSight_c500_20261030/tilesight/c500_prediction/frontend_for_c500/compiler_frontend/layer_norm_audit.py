"""Independent raw two-pass LayerNorm -> complete candidate semantic audit.

Full source/native qualification is insufficient alone: every buffer, address,
control, serial recurrence, math/precision, helper, unique native cost inclusion
and real IR output path is independently specified below, never assembler-read.
"""
from dataclasses import fields,is_dataclass
import math
from .layer_norm_contract import validate_sources
from .two_pass_native_facts import describe
from .buffer_audit import expected_buffers,DT
from .strict_spec_audit import check_spec
from .native_partition_audit import check_partitions
from .native_group_spec_audit import structural_view
from .additive_audit import C,S,E,L
from .address_audit import check_addresses
from .layer_norm_value_audit import check_values
from .rich_audit import bounded
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

def audit(bundle,ir,alignment=()):
 by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});nodes={n.id:n for n in ir.nodes};lines=[];errors=[]
 def check(key,ok,detail):
  refs=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent two-pass layer '+key,'selected core') for k in ('tir','compile_input','llvm'));lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else '?','actual source/typed native execution','compiled fact',tuple(nodes),None,detail,'mapped' if ok else 'conflict','' if ok else detail))
  if not ok:errors.append(Diagnostic('LAYER_'+key.upper(),'error',detail,tuple(nodes),'blocks build/freeze/analyze'))
 try:
  validate_ir(ir);data,f=validate_sources(bundle);_,t,m,h,ll,r=data;N=f['columns'];W=N//128;G=W//8;staged=f['staged'];dt=DT[f['dtype']];native=describe(ll,m['parameters'],N);stage=ir.stages[0]
  check('launch_ABI',len(ir.stages)==1 and stage.role=='core' and stage.symbol==m['symbol'] and tuple(v.value for v in stage.grid)==t['grid'] and tuple(v.value for v in stage.block)==(128,1,1) and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((v.formal,v.actual,v.position,v.identity) for v in stage.bindings)==tuple((a,b,c,'public_output' if b=='y' else 'public_input') for a,b,c in h['bindings']),'actual launch, device identity and host/public argument binding')
  actual=[(v.symbol,v.parameters,v.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in v.instructions]) for v in ir.native_functions];want=[(v['symbol'],v['parameters'],tuple(v['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in v['instructions']]) for v in ll['reachable']];check('native_complete',actual==want and ir.excluded_functions==ll['excluded_functions'],'all typed native SSA/CFG/conditions/memory/helper instructions retained')
  def refs(v):
   if isinstance(v,SourceRef):yield v
   elif is_dataclass(v):
    for fd in fields(v):yield from refs(getattr(v,fd.name))
   elif isinstance(v,(tuple,list)):
    for x in v:yield from refs(x)
  hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};check('source_hashes',all(hashes.get(v.artifact_id)==v.sha256 for v in refs(ir)),'every semantic source field hash-pinned')
  expected=expected_buffers(by,t,m)
  for key in ('x','weight','bias','y'):expected[key]['identity']='public_output' if key=='y' else 'public_input'
  def buf(key,typ,n=1,space='private',alias=None,offset=None):expected[key]={'shape':(n,),'strides':(1,),'dtype':typ,'space':space,'alias':alias,'offset':offset}
  buf('workspace_1','fp32',128,'shared',None,N*2 if staged else 0);buf('workspace','fp32',128,'shared','workspace_1',0)
  if staged:expected['shared_buf']['offset']=0;buf('fold_word',dt);buf('fold_value','fp32')
  for key in ('weight_local_cast_1','bias_local_cast_2','y_local_cast'):buf(key,dt,8)
  for p in ('p1_','p2_'):
   buf(p+'workspace_peer','fp32');buf(p+'lane_identity_token','i32')
   for k in range(7):buf(p+'exchange_value_'+str(k),'fp32')
  controls={};maths={};moves={};syncs={};domains={'threads':('threads','tx',128,'root'),'input_groups':('vector','ig',G,'root'),'output_groups':('vector','og',G,'root'),'output_lanes':('vector','ov',8,'root')};deps=set();exchanges={};supports={};groups={};root=[];partitions={}
  def tree(key,kind,ch,domain=None,scope='root'):controls[key]=(kind,tuple(ch),domain,None,scope);return key
  def calc(key,expr,reads,writes,index=(C(0),),wds=('threads',),scope='root',part=None,denom=1):
   maths[key]=(expr,tuple(reads),tuple(writes),tuple(index),1,tuple(wds),scope)
   if part:partitions[key]=(native['parts'][part],denom)
   return key
  def mem(key,src,dst,si=(C(0),),di=(C(0),),amount=4,wds=('threads',),scope='root'):moves[key]=(src,dst,tuple(si),tuple(di),amount,tuple(wds),scope,None);return key
  col=E('add',E('mul',S('ig'),C(1024)),E('mul',S('tx'),C(8)));cp=mem('load_input','x','shared_buf' if staged else 'x_local',(S('bx'),col),(C(0),col) if staged else (E('mul',S('ig'),C(8)),),16,('threads','input_groups'));root.append(tree('input_copy_vector','vector',(cp,),'input_groups'))
  if staged:syncs['input_ready']='barrier';root.append('input_ready')
  else:
   domains['cast_groups']=('vector','cg',W//4,'root');domains['cast_lanes']=('vector','cv',4,'root');ix=E('add',E('mul',S('cg'),C(4)),S('cv'));cast=calc('cast_input',E('cast',L('x_local',dt,ix),t='fp32'),('x_local',),('x_f32',),(ix,),('threads','cast_groups','cast_lanes'),part='input1',denom=W);root.append(tree('cast_group_vector','vector',(tree('cast_lane_vector','vector',(cast,),'cast_lanes'),),'cast_groups'))
  for number in (1,2):
   p='p'+str(number)+'_';sc=p+'fold_scope';rv=p+'rv';dom=p+'private_fold';domains[dom]=('serial',rv,W,sc);expanded=[];children=[]
   if number==2:
    if staged:syncs['p2_start']='barrier';root.append('p2_start')
    else:
     domains['square_lanes']=('vector','sq',W,'root');v=E('sub',L('x_f32','fp32',S('sq')),L('mean_val'),t='fp32');sq=calc('square_deviation',E('mul',v,v,t='fp32'),('x_f32','mean_val'),('x_f32',),(S('sq'),),('threads','square_lanes'),part='squares',denom=W);root.append(tree('square_vector','vector',(sq,),'square_lanes'))
   target='x_f32' if staged else 'acc';init=calc(p+'initialize_sum',C(0.,'fp32'),(),(target,));expanded.append(init);children.append(init);body=[]
   if staged:
    ix=E('add',E('mul',S(rv),C(128)),S('tx'));body.append(mem(p+'read_word','shared_buf','fold_word',(C(0),ix),amount=2,wds=('threads',dom),scope=sc));cast=calc(p+'cast_word',E('cast',L('fold_word',dt),t='fp32'),('fold_word',),('fold_value',),wds=('threads',dom),scope=sc);expanded.append(cast);body.append(cast);v=L('fold_value')
    if number==2:v=E('sub',v,L('mean_val'),t='fp32');v=E('mul',v,v,t='fp32')
    reads=(target,'fold_value')+(('mean_val',) if number==2 else ())
   else:ix=E('add',E('mul',E('bit_and',S(rv),C(G-1)),C(8)),E('shift_right',S(rv),C(int(math.log2(G)))));v=L('x_f32','fp32',ix);reads=('acc','x_f32')
   add=calc(p+'private_add',E('add',L(target),v,t='fp32'),reads,(target,),wds=('threads',dom),scope=sc);expanded.append(add);body.append(add);lp=p+'private_loop';children.append(tree(lp,'for',body,dom,sc));deps.add((add,add,lp,1))
   if staged:
    init=calc(p+'initialize_acc',C(0.,'fp32'),(),('acc',));seed=calc(p+'seed_acc',E('add',L('acc'),L('x_f32'),t='fp32'),('acc','x_f32'),('acc',));expanded.extend((init,seed));children.extend((init,seed))
   owner=p+'native_fold';groups[owner]={'expanded':tuple(expanded),'domains':('threads',)};parts=native['parts']['private'+str(number)]+(native['parts']['input1'] if staged and number==1 else native['parts']['squares'] if staged else []);partitions[owner]=(parts,1);root.append(tree(owner+'_region','sequence',children))
   if staged or number==2:syncs[p+'private_ready']='barrier';root.append(p+'private_ready')
   workspace='workspace_1' if number==1 else 'workspace';peer=p+'workspace_peer';acc='acc'
   for suffix in ('workspace_entry_0','workspace_ready_0'):syncs[p+suffix]='barrier'
   root.extend((p+'workspace_entry_0',mem(p+'workspace_store_0',acc,workspace,di=(S('tx'),)),p+'workspace_ready_0',mem(p+'workspace_peer_load_0',workspace,peer,(E('bit_xor',S('tx'),C(64)),)),calc(p+'shared_add_0',E('add',L(acc),L(peer),t='fp32'),(acc,peer),(acc,))))
   for k in range(7):
    key=p+'exchange_'+str(k);old=p+'exchange_value_3' if k==4 else acc;op=ExchangeOperation('bpermute' if k<2 else 'dpp',acc,old,64,[32,16,296,260,276,78,177][k],15,{3:5,4:10}.get(k,15),False,E('bit_xor',E('mod',S('tx'),C(64)),C(32 if k==0 else 16)) if k<2 else None);syncs[key]='shuffle';exchanges[key]=(op,tuple(dict.fromkeys((old,acc))),(p+'exchange_value_'+str(k),));root.append(key)
    if k!=3:root.append(calc(p+'lane_add_'+str(k),E('add',L(acc),L(p+'exchange_value_'+str(k)),t='fp32'),(acc,p+'exchange_value_'+str(k)),(acc,)))
   lane=native['lanes'][number-1];support=NativeSupport('lane_identity',tuple(v['id'] for v in lane),4,'per participating thread, actual retained native lane helpers','c500.native_laneid.fp32_proxy/1',('read physical active lane identity',));supports[p+'lane_identity_support']=(support,(),(p+'lane_identity_token',),4,('threads',));root.append(p+'lane_identity_support')
   if number==1:root.append(calc('compute_mean',E('mul',L('acc'),C(1./N,'fp32'),t='fp32'),('acc',),('mean_val',),part='mean'))
  root.append(calc('compute_rstd',E('rsqrt',E('add',E('div',L('acc'),C(float(N),'fp32'),t='fp32'),C(1e-5,'fp32'),t='fp32'),t='fp32'),('acc',),('rstd',),part='rstd'))
  if staged:
   syncs['output_ready']='barrier';root.append('output_ready');domains['local_copy_groups']=('vector','lc',G,'root');col=E('add',E('mul',S('lc'),C(1024)),E('mul',S('tx'),C(8)));cp=mem('shared_to_local','shared_buf','x_local',(C(0),col),(E('mul',S('lc'),C(8)),),16,('threads','local_copy_groups'));root.append(tree('local_copy_vector','vector',(cp,),'local_copy_groups'))
  col=E('add',E('mul',S('og'),C(1024)),E('mul',S('tx'),C(8)));body=[mem('load_weight','weight','weight_local_cast_1',(col,),amount=16,wds=('threads','output_groups')),mem('load_bias','bias','bias_local_cast_2',(col,),amount=16,wds=('threads','output_groups'))];ix=E('add',E('mul',S('og'),C(8)),S('ov'));x=E('sub',E('cast',L('x_local',dt,ix),t='fp32'),L('mean_val'),t='fp32');w=E('cast',L('weight_local_cast_1',dt,S('ov')),t='fp32');b=E('cast',L('bias_local_cast_2',dt,S('ov')),t='fp32');expr=E('cast',E('add',E('mul',E('mul',x,L('rstd'),t='fp32'),w,t='fp32'),b,t='fp32'),t=dt);out=calc('output_value',expr,('x_local','mean_val','rstd','weight_local_cast_1','bias_local_cast_2'),('y_local_cast',),(S('ov'),),('threads','output_groups','output_lanes'),part='output',denom=W);body.extend((tree('output_lane_vector','vector',(out,),'output_lanes'),mem('store_output','y_local_cast','y',di=(S('bx'),col),amount=16,wds=('threads','output_groups'))));root.append(tree('output_group_vector','vector',body,'output_groups'));tree('thread_region','parallel',root,'threads')
  primitives=check_partitions(by,ll,ir,partitions,check);view=structural_view(ir,groups,check);standalone={key:work for key,work in primitives.items() if key not in groups};types={key:(maths[key][0].dtype,expected[maths[key][2][0]]['dtype'],';'.join(sorted({v.execution_dtype for v in work})),'fp32') for key,work in standalone.items()};check_spec(view,expected,controls,maths,moves,syncs,domains,deps,exchanges,None,1,check,primitive_specs=standalone,type_specs=types,support_specs=supports);check('addresses',not check_addresses(ir),str(check_addresses(ir)));check('resource',next(v.fact.value for v in ir.resources if v.name=='dynamic_shared_memory_bytes')==f['dynamic_shared'],'actual dynamicshared distinct from logical private/shared buffers');check('normalization',any(v.id=='two_pass_native_CSE_and_literal_loops' for v in ir.alignments),'explicit exact native ownership/CSE/source schedule performance projection')
  if not errors:out=bounded(check_values,ir,N);check('actual_IR_values',out['status']=='pass',str(out))
 except Exception as ex:check('review_gap',False,type(ex).__name__+': '+str(ex))
 return EvidenceAudit('ts-c500.evidence-audit/2','partial' if errors else 'pass','independent-two-pass-layer-norm/1','full independently authored public/private/shared allocations/address/tree/serialcarry/helper/math/precision/nativecount and exclusive costgroup specification, then actual typed IR values; never assembler/Builder',tuple(lines),tuple(errors),'original4096private/8192shared FP16/BF16, grouped native cost phase schedule and fixed/2 proxies, bounded synthetic values; no originalinput/deviceULP/FTZ/finalISA/physicalcost proof')
