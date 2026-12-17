"""Independently authored full execution specification for shifted affine rows.

No assembler/extractor/Builder imports. Qualified compiler macros are only the
raw source baseline; candidate roots/views/values/address/count/phase ownership
are checked separately, then candidate byte semantics executed.
"""
from dataclasses import fields,is_dataclass
import math,re
from .shifted_norm_contract import validate_sources
from .shifted_native_facts import describe
from .row_norm_binding import proof as binding_proof
from .buffer_audit import expected_buffers,DT
from .strict_spec_audit import check_spec
from .native_partition_audit import check_partitions
from .additive_audit import C,S,E,L
from .address_audit import check_addresses
from .shifted_norm_value_audit import check_values
from .rich_audit import bounded
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

def _padded_branch_evidence(ll,block_threads):
 fn=ll['reachable'][0];ins=fn['instructions'];defs={i['result']:i for i in ins if i['result']};branches=[i for i in ins if i['opcode']=='br' and len(i['successors'])>1]
 if not branches:return ()
 if block_threads!=128 or len(branches)!=4:raise ValueError('padded coordinate branch inventory differs from two input/output guards')
 counts=[]
 for branch in branches:
  cmp=defs.get(branch['operands'][0]);
  if cmp is None or cmp['opcode']!='icmp':raise ValueError('padded branch is not controlled by an integer comparison')
  match=re.fullmatch(r'%[^ ]+ = icmp ult i32 (%[^,]+), (\d+)',cmp['text'])
  if match is None:raise ValueError('padded branch predicate is outside unsigned thread-id limit domain')
  thread=defs.get(match[1].removeprefix('%'))
  if thread is None or thread['opcode']!='call' or 'llvm.mxc.thread.id.x' not in thread['callees']:raise ValueError('padded branch coordinate is not threadIdx.x')
  counts.append(int(match[2]))
 if sorted(counts)!=[68,68,196,196]:raise ValueError('padded branch guards do not match 128 first-group plus 68 second-group threads')
 return tuple(i['id'] for i in branches)

def audit(bundle,ir,alignment=()):
 by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});nodes={n.id:n for n in ir.nodes};lines=[];errors=[]
 def check(key,ok,detail):
  refs=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent shifted affine '+key,'selected core') for k in ('tir','compile_input','llvm'));lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else '?','actual source/typed native execution','compiled fact',tuple(nodes),None,detail,'mapped' if ok else 'conflict','' if ok else detail))
  if not ok:errors.append(Diagnostic('SHIFTED_'+key.upper(),'error',detail,tuple(nodes),'blocks build/freeze/analyze'))
 try:
  validate_ir(ir);data,f=validate_sources(bundle);_,t,m,h,ll,r=data;N=f['columns'];P=f['padded_columns'];W=P//128;G=W//4;inst=f['instance'];padded=bool(f.get('padded_variant'));dt=DT[f['dtype']];binding=binding_proof(by,t,inst);native=describe(ll,m['parameters'],N,P);stage=ir.stages[0]
  check('launch_ABI',len(ir.stages)==1 and stage.role=='core' and stage.symbol==m['symbol'] and tuple(v.value for v in stage.grid)==t['grid'] and tuple(v.value for v in stage.block)==(128,1,1) and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((v.formal,v.actual,v.position) for v in stage.bindings)==h['bindings'] and all(v.identity==('kernel_view' if v.actual in ('x','y') else 'public_input') for v in stage.bindings),'selected device identity, actual host/core/public argument slots and proved views')
  actual=[(v.symbol,v.parameters,v.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in v.instructions]) for v in ir.native_functions];want=[(v['symbol'],v['parameters'],tuple(v['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in v['instructions']]) for v in ll['reachable']];check('native_complete',actual==want and ir.excluded_functions==ll['excluded_functions'],'complete native typed SSA/CFG/helper/condition/address content')
  def refs(v):
   if isinstance(v,SourceRef):yield v
   elif is_dataclass(v):
    for fd in fields(v):yield from refs(getattr(v,fd.name))
   elif isinstance(v,(tuple,list)):
    for x in v:yield from refs(x)
  hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};check('source_hashes',all(hashes.get(v.artifact_id)==v.sha256 for v in refs(ir)),'all IR source claims pinned to admitted evidence')
  binding_ids=set(binding['source_ids']);view_ids=('public_x','public_y','x','y');check('view_source_binding',all(binding_ids<={v.artifact_id for v in next(b for b in ir.buffers if b.id==key).sources} for key in view_ids),'each public/core view retains exact admitted operator/kernel/inherited-parent source proof, not shape-product alone')
  # Buffer parser receives independently established core-view metadata ONLY
  # after exact frozen wrapper proof. Original NCHW roots are checked below.
  from types import SimpleNamespace
  core_inputs={'tensors':[dict(x,shape=t['buffers'][x['name']]['shape'],stride=t['buffers'][x['name']]['strides']) for x in by['inputs'].payload['tensors']]};expected=expected_buffers({**by,'inputs':SimpleNamespace(payload=core_inputs)},t,m)
  for key in ('x','y'):expected[key].update(identity='kernel_view',alias='public_'+key,offset=0)
  for key in ('weight','bias'):expected[key]['identity']='public_input'
  for key in ('public_x','public_y'):expected[key]={'shape':binding['public_shape'],'strides':binding['public_strides'],'dtype':dt,'space':'global','alias':None,'offset':None,'identity':'public_input' if key=='public_x' else 'public_output'}
  def buf(key,typ,n=1,space='private',alias=None,offset=None):expected[key]={'shape':(n,),'strides':(1,),'dtype':typ,'space':space,'alias':alias,'offset':offset}
  buf('workspace_1','fp32',128,'shared',None,0);buf('workspace','fp32',128,'shared','workspace_1',0);buf('input_words',dt,4);buf('shift_word',dt)
  if inst:buf('scale_word',dt);buf('bias_word',dt)
  else:buf('weight_local_cast_1',dt,4);buf('bias_local_cast_2',dt,4)
  buf('y_local_cast',dt,4)
  for p in ('p1_','p2_'):
   buf(p+'workspace_peer','fp32');buf(p+'lane_identity_token','i32')
   for k in range(7):buf(p+'exchange_value_'+str(k),'fp32')
  controls={};maths={};moves={};syncs={};domains={'threads':('threads','tx',128,'root'),'input_groups':('vector','ig',G,'root'),'input_lanes':('vector','iv',4,'root'),'output_groups':('vector','og',G,'root'),'output_lanes':('vector','ov',4,'root')};deps=set();exchanges={};supports={};root=[];partitions={}
  if padded:
   domains.update(active_input_vectors=('vector','active_input_vector',N//4,'root','active_input_vector','N/4 active 8-byte copies from the source mask'),active_input_values=('vector','active_input_value',N,'root','active_input_value','N valid center scalar values from j<N'),padded_square_values=('vector','padded_square_value',P,'root','padded_square_value','padded square runs for all TIR lanes, including selected zero padding'),active_output_vectors=('vector','active_output_vector',N//4,'root','active_output_vector','N/4 active 8-byte stores from the source output predicate'),active_output_values=('vector','active_output_value',N,'root','active_output_value','N valid affine output scalar values from j<N'))
  def tree(key,kind,ch,domain=None,scope='root',condition=None):controls[key]=(kind,tuple(ch),domain,condition,scope);return key
  def calc(key,expr,reads,writes,index=(C(0),),wds=('threads',),scope='root',part=None,denom=1,inc=()):
   maths[key]=(expr,tuple(reads),tuple(writes),tuple(index),1,tuple(wds),scope,tuple(inc))
   if part:partitions[key]=(native['parts'][part],denom)
   return key
  def mem(key,src,dst,si=(C(0),),di=(C(0),),amount=4,wds=('threads',),scope='root',smask=None,dmask=None,inc=()):
   moves[key]=(src,dst,tuple(si),tuple(di),amount,tuple(wds),scope,None,smask,dmask,tuple(inc)) if smask is not None or dmask is not None or inc else (src,dst,tuple(si),tuple(di),amount,tuple(wds),scope,None)
   return key
  if inst:
   channel=E('mod',S('bx'),C(f['channels']));root.extend((mem('load_row_scale','weight','scale_word',(channel,),amount=2),calc('cast_row_scale',E('cast',L('scale_word',dt),t='fp32'),('scale_word',),('scale',),part='weight'),mem('load_row_bias','bias','bias_word',(channel,),amount=2),calc('cast_row_bias',E('cast',L('bias_word',dt),t='fp32'),('bias_word',),('bias_row',),part='bias')))
  root.extend((mem('load_row_shift','x','shift_word',(E('min',S('bx'),C(f['rows']-1)),C(0)),amount=2),calc('cast_row_shift',E('cast',L('shift_word',dt),t='fp32'),('shift_word',),('shift',),part='shift')))
  col=E('add',E('mul',S('ig'),C(512)),E('mul',S('tx'),C(4)));ix=E('add',E('mul',S('ig'),C(4)),S('iv'));group_active=E('lt',E('add',E('mul',S('ig'),C(32)),E('floordiv',S('tx'),C(4))),C(49),t='bool') if padded else None;input_scalar_domains=('active_input_values',) if padded else ('threads','input_groups','input_lanes');input_scalar_inc=('threads','input_groups','input_lanes') if padded else ();input_vector_domains=('active_input_vectors',) if padded else ('threads','input_groups');input_vector_inc=('threads','input_groups') if padded else ();load=mem('load_input_group','x','input_words',(S('bx'),col),amount=8,wds=input_vector_domains,smask=group_active,inc=input_vector_inc);center_expr=E('select',group_active,E('sub',E('cast',L('input_words',dt,S('iv')),t='fp32'),L('shift'),t='fp32'),C(0.,'fp32'),t='fp32') if padded else E('sub',E('cast',L('input_words',dt,S('iv')),t='fp32'),L('shift'),t='fp32');center=calc('center_input',center_expr,('input_words','shift'),('centered_row',),(ix,),input_scalar_domains,part='center',denom=W,inc=input_scalar_inc);v=L('centered_row','fp32',ix);square_domains=('padded_square_values',) if padded else input_scalar_domains;square_inc=('threads','input_groups','input_lanes') if padded else input_scalar_inc;square=calc('square_centered',E('mul',v,v,t='fp32'),('centered_row',),('squares',),(ix,),square_domains,part='square',denom=W,inc=square_inc);root.append(tree('input_group_vector','vector',(load,tree('input_lane_vector','vector',(center,square),'input_lanes')),'input_groups'))
  for number,(source,acc,workspace) in enumerate((('centered_row','acc','workspace_1'),('squares','acc_squares','workspace')),1):
   p='p'+str(number)+'_';sc=p+'fold_scope';domain=p+'private_fold';rv=p+'rv';domains[domain]=('serial',rv,W,sc);root.append(calc(p+'initialize_sum',C(0.,'fp32'),(),(acc,)));ix=E('add',E('mul',E('bit_and',S(rv),C(G-1)),C(4)),E('shift_right',S(rv),C(int(math.log2(G)))));add=calc(p+'private_add',E('add',L(acc),L(source,'fp32',ix),t='fp32'),(acc,source),(acc,),wds=('threads',domain),scope=sc,part='private'+str(number),denom=W);lp=p+'private_loop';root.append(tree(lp,'for',(add,),domain,sc));deps.add((add,add,lp,1))
   if number==2:syncs['p2_private_ready']='barrier';root.append('p2_private_ready')
   for suffix in ('workspace_entry_0','workspace_ready_0'):syncs[p+suffix]='barrier'
   peer=p+'workspace_peer';root.extend((p+'workspace_entry_0',mem(p+'workspace_store_0',acc,workspace,di=(S('tx'),)),p+'workspace_ready_0',mem(p+'workspace_peer_load_0',workspace,peer,(E('bit_xor',S('tx'),C(64)),)),calc(p+'shared_add_0',E('add',L(acc),L(peer),t='fp32'),(acc,peer),(acc,))))
   for k in range(7):
    key=p+'exchange_'+str(k);old=p+'exchange_value_3' if k==4 else acc;op=ExchangeOperation('bpermute' if k<2 else 'dpp',acc,old,64,[32,16,296,260,276,78,177][k],15,{3:5,4:10}.get(k,15),False,E('bit_xor',E('mod',S('tx'),C(64)),C(32 if k==0 else 16)) if k<2 else None);syncs[key]='shuffle';exchanges[key]=(op,tuple(dict.fromkeys((old,acc))),(p+'exchange_value_'+str(k),));root.append(key)
    if k!=3:root.append(calc(p+'lane_add_'+str(k),E('add',L(acc),L(p+'exchange_value_'+str(k)),t='fp32'),(acc,p+'exchange_value_'+str(k)),(acc,)))
   lane=native['lanes'][number-1];support=NativeSupport('lane_identity',tuple(v['id'] for v in lane),4,'per participating thread, actual retained native lane helpers','c500.native_laneid.fp32_proxy/1',('read physical active lane identity',));supports[p+'lane_identity_support']=(support,(),(p+'lane_identity_token',),4,('threads',));root.append(p+'lane_identity_support')
  root.append(calc('compute_mean',E('mul',L('acc'),C(1./N,'fp32'),t='fp32'),('acc',),('mean_val',),part='mean'));mean=L('mean_val');arg=E('add',E('sub',E('div',L('acc_squares'),C(float(N),'fp32'),t='fp32'),E('mul',mean,mean,t='fp32'),t='fp32'),C(1e-5,'fp32'),t='fp32');root.append(calc('compute_rstd',E('rsqrt',arg,t='fp32'),('acc_squares','mean_val'),('rstd',),part='rstd'))
  if inst:root.append(calc('scale_rstd',E('mul',L('scale'),L('rstd'),t='fp32'),('scale','rstd'),('scale',),part='scale'))
  col=E('add',E('mul',S('og'),C(512)),E('mul',S('tx'),C(4)));ix=E('add',E('mul',S('og'),C(4)),S('ov'));x=E('sub',L('centered_row','fp32',ix),L('mean_val'),t='fp32');body=[]
  if inst:expr=E('cast',E('add',E('mul',x,L('scale'),t='fp32'),L('bias_row'),t='fp32'),t=dt);reads=('centered_row','mean_val','scale','bias_row')
  else:
   channel=E('add',E('mul',E('mod',S('bx'),C(32)),C(4)),E('floordiv',col,C(1024)));body.extend((mem('load_output_weight','weight','weight_local_cast_1',(channel,),amount=2,wds=('threads','output_groups')),mem('load_output_bias','bias','bias_local_cast_2',(channel,),amount=2,wds=('threads','output_groups'))));w=E('cast',L('weight_local_cast_1',dt),t='fp32');b=E('cast',L('bias_local_cast_2',dt),t='fp32');expr=E('cast',E('add',E('mul',E('mul',x,L('rstd'),t='fp32'),w,t='fp32'),b,t='fp32'),t=dt);reads=('centered_row','mean_val','rstd','weight_local_cast_1','bias_local_cast_2')
  output_scalar_domains=('active_output_values',) if padded else ('threads','output_groups','output_lanes');output_scalar_inc=('threads','output_groups','output_lanes') if padded else ();output_vector_domains=('active_output_vectors',) if padded else ('threads','output_groups');output_vector_inc=('threads','output_groups') if padded else ();value=calc('output_value',expr,reads,('y_local_cast',),(S('ov'),),output_scalar_domains,part='output',denom=W,inc=output_scalar_inc);out_vec=tree('output_lane_vector','vector',(value,),'output_lanes');out_active=E('lt',E('add',E('mul',S('og'),C(32)),E('floordiv',S('tx'),C(4))),C(49),t='bool') if padded else None;store=mem('store_output','y_local_cast','y',di=(S('bx'),col),amount=8,wds=output_vector_domains,dmask=out_active,inc=output_vector_inc)
  if padded:root.append(tree('output_group_vector','vector',(tree('output_group_active','if',(out_vec,store),condition=out_active),),'output_groups'))
  else:body.extend((out_vec,store));root.append(tree('output_group_vector','vector',body,'output_groups'))
  tree('thread_region','parallel',root,'threads')
  conditional_branches=_padded_branch_evidence(ll,t['block'][0]) if padded else ();check('native_predicate_evidence',conditional_branches==native['conditional_branches'],'independent LLVM audit confirms exact threadIdx.x<196 and <68 branch set for the two padded vector guards')
  primitive=check_partitions(by,ll,ir,partitions,check,conditional_branches);types={key:(maths[key][0].dtype,expected[maths[key][2][0]]['dtype'],';'.join(sorted({v.execution_dtype for v in work})),'fp32') for key,work in primitive.items()};check_spec(ir,expected,controls,maths,moves,syncs,domains,deps,exchanges,None,1,check,primitive_specs=primitive,type_specs=types,support_specs=supports);address_errors=check_addresses(ir,allow_masked=padded);check('addresses',not address_errors,str(address_errors))
  if padded:
   load=nodes.get('load_input_group');store=nodes.get('store_output');want_in=E('lt',E('add',E('mul',S('ig'),C(32)),E('floordiv',S('tx'),C(4))),C(49),t='bool');want_out=E('lt',E('add',E('mul',S('og'),C(32)),E('floordiv',S('tx'),C(4))),C(49),t='bool');check('padded_mask_semantics',load is not None and load.address.mask==want_in and store is not None and store.destination_address.mask==want_out and nodes.get('output_group_active') is not None and nodes['output_group_active'].condition==want_out and next(v.extent.value for v in ir.domains if v.id=='active_input_vectors')==N//4 and next(v.extent.value for v in ir.domains if v.id=='active_output_vectors')==N//4 and next(v.extent.value for v in ir.domains if v.id=='active_input_values')==N and next(v.extent.value for v in ir.domains if v.id=='padded_square_values')==P and next(v.extent.value for v in ir.domains if v.id=='active_output_values')==N,'exact source vector guard; center/output count valid elements, square includes every padded zero lane; participants not multiplied')
  check('resource',next(v.fact.value for v in ir.resources if v.name=='dynamic_shared_memory_bytes')==f['dynamic_shared'],'recorded dynamicshared resource separate from logical scratch aliases');check('normalization_relations',{v.id for v in ir.alignments}>={'original_public_row_views','shifted_two_moments_native'}|({'masked_784_activity'} if padded else set()),'public view/broadcast/CSE/native unique work normalization explicitly retained')
  if not errors:result=bounded(check_values,ir,N,inst);check('actual_IR_values',result['status']=='pass',str(result))
 except Exception as ex:check('review_gap',False,type(ex).__name__+': '+str(ex))
 return EvidenceAudit('ts-c500.evidence-audit/2','partial' if errors else 'pass','independent-shifted-two-moment-affine/1','complete independently authored buffer/view/byte/domain/carry/collective/math/precision/primitiveowner specification and actual IR values; no assembler/Builder dependency',tuple(lines),tuple(errors),'original nonpadded FP16/BF16 Group4096/Instance1024, synthetic full-row128thread evidence, declared source schedule/issued-byte and whole SDK/generic primitive proxies; not originalinput/deviceULP/FTZ/finalISA/physicalcost proof')
