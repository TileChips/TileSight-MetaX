"""Independent raw RMS source/native -> complete execution IR audit.

Never imports the family assembler or Builder. Whole native macro identity
alone is not semantic acceptance: every candidate buffer/node/address/domain/
carry/collective/work/primitive owner is independently specified and checked.
"""
from dataclasses import fields,is_dataclass,replace
from .rms_contract import validate_sources
from .closed_rsqrt import match_helpers
from .buffer_audit import expected_buffers,DT
from .strict_spec_audit import check_spec
from .additive_audit import C,S,E,L
from .parsers.maca_expressions import copy_accesses
from .value_work_audit import check_native_work,representation
from .native_loop_domains import prove_loop_domains
from .literal_native_demands import POLICY
from .rms_value_audit import check_values
from .rich_audit import bounded
from .address_audit import check_addresses
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

def audit(bundle,ir,alignment=()):
 by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});nodes={n.id:n for n in ir.nodes};lines=[];errors=[]
 def check(key,ok,detail):
  refs=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent RMS '+key,'selected core') for k in ('tir','compile_input','llvm'));lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else '?','actual source/typed native execution','compiled fact',tuple(nodes),None,detail,'mapped' if ok else 'conflict','' if ok else detail))
  if not ok:errors.append(Diagnostic('RMS_'+key.upper(),'error',detail,tuple(nodes),'blocks build/freeze/analyze'))
 try:
  validate_ir(ir);data,f=validate_sources(bundle);_,t,m,h,ll,r=data;N=f['columns'];width=f['width'];groups=f['groups'];dt=DT[f['dtype']];native=[i for fn in ll['reachable'] for i in fn['instructions']];stage=ir.stages[0];check('launch_ABI',len(ir.stages)==1 and stage.role=='core' and stage.symbol==m['symbol'] and tuple(v.value for v in stage.grid)==t['grid'] and tuple(v.value for v in stage.block)==(128,1,1) and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((v.formal,v.actual,v.position) for v in stage.bindings)==h['bindings'],'actual device/core and public/host/workspace identities separate')
  actual=[(v.symbol,v.parameters,v.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in v.instructions]) for v in ir.native_functions];want=[(v['symbol'],v['parameters'],tuple(v['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in v['instructions']]) for v in ll['reachable']];check('native_complete',actual==want and ir.excluded_functions==ll['excluded_functions'],'complete native typed SSA/CFG/operands/conditions/memory/helper closure')
  def refs(v):
   if isinstance(v,SourceRef):yield v
   elif is_dataclass(v):
    for field in fields(v):yield from refs(getattr(v,field.name))
   elif isinstance(v,(tuple,list)):
    for z in v:yield from refs(z)
  hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};check('source_hashes',all(hashes.get(v.artifact_id)==v.sha256 for v in refs(ir)),'every semantic evidence field hash-pinned')
  expected=expected_buffers(by,t,m)
  for tensor in by['inputs'].payload['tensors']:
   if tensor['name'] not in ('x','weight') or DT[tensor['dtype']]!=dt:raise ValueError('public input dtype/name identity conflict')
  for key in ('x','weight','y'):expected[key]['identity']='public_output' if key=='y' else 'public_input'
  expected['shared_buf']['offset']=0;expected['workspace']={'shape':(128,),'strides':(1,),'dtype':'fp32','space':'shared','alias':None,'offset':N*2}
  for key,typ,length in [('sum_input',dt,1),('sum_float','fp32',1),('square_value','fp32',1),('weight_local_cast_1',dt,8),('y_local_cast',dt,8),('workspace_peer','fp32',1),('lane_identity_token','i32',1),*(('exchange_value_'+str(k),'fp32',1) for k in range(7))]:expected[key]={'shape':(length,),'strides':(1,),'dtype':typ,'space':'private','alias':None,'offset':None}
  controls={};maths={};moves={};syncs={};exchanges={};domains={'threads':('threads','tx',128,'root'),'input_groups':('vector','i',groups,'root'),'squares':('serial','k',width-int(f['seed_eliminated']),'sum_scope'),'local_copy_groups':('vector','cg',groups,'root'),'output_groups':('vector','og',groups,'root'),'output_lanes':('vector','ov',8,'root')};deps={('add_square','add_square','square_sum_loop',1)};root=[]
  def tree(key,kind,ch,domain=None,cond=None,scope='root'):controls[key]=(kind,tuple(ch),domain,cond,scope);return key
  def calc(key,expr,reads,writes,index=(C(0),),wds=('threads',),scope='root'):maths[key]=(expr,tuple(reads),tuple(writes),tuple(index),1,tuple(wds),scope);return key
  def mem(key,src,dst,si=(C(0),),di=(C(0),),amount=4,wds=('threads',),scope='root',physical=None):moves[key]=(src,dst,tuple(si),tuple(di),amount,tuple(wds),scope,physical);return key
  raw=next(v for v in copy_accesses(by['compile_input'].payload) if v['left'] and v['right'] and v['right']['buffer']=='x' and v['left']['buffer']=='shared_buf');load=mem('input_to_shared','x','shared_buf',amount=16,wds=('threads','input_groups'),physical=(raw['right']['offset'],raw['left']['offset']));root.append(tree('input_copy_vector','vector',(load,),'input_groups'));root.append('input_ready');syncs['input_ready']='barrier';root.append(mem('read_seed','shared_buf','sum_input',(C(0),S('tx')),amount=2));root.append(calc('cast_seed',E('cast',L('sum_input',dt),t='fp32'),('sum_input',),('sum_float',)));v=L('sum_float');root.append(calc('seed_squares',E('mul',v,v,t='fp32'),('sum_float',),('xsq_f32',)))
  if not f['seed_eliminated']:
   root=[v for v in root if v not in ('read_seed','cast_seed','seed_squares')]
   for key in ('read_seed',):moves.pop(key)
   for key in ('cast_seed','seed_squares'):maths.pop(key)
   root.append(calc('initialize_squares',C(0.,'fp32'),(),('xsq_f32',)))
  ix=E('add',E('mul',E('add',S('k'),C(1)) if f['seed_eliminated'] else S('k'),C(128)),S('tx'));read=mem('read_square_input','shared_buf','sum_input',(C(0),ix),amount=2,wds=('threads','squares'),scope='sum_scope');cast=calc('cast_square_input',E('cast',L('sum_input',dt),t='fp32'),('sum_input',),('sum_float',),wds=('threads','squares'),scope='sum_scope');mul=calc('square_input',E('mul',v,v,t='fp32'),('sum_float',),('square_value',),wds=('threads','squares'),scope='sum_scope');add=calc('add_square',E('add',L('xsq_f32'),L('square_value'),t='fp32'),('xsq_f32','square_value'),('xsq_f32',),wds=('threads','squares'),scope='sum_scope');root.append(tree('square_sum_loop','for',(read,cast,mul,add),'squares',scope='sum_scope'));root.append(calc('seed_sumsq',L('xsq_f32'),('xsq_f32',),('sumsq',)));root.append('private_ready');syncs['private_ready']='barrier'
  syncs['workspace_entry_0']=syncs['workspace_ready_0']='barrier';root.extend(('workspace_entry_0',mem('workspace_store_0','sumsq','workspace',di=(S('tx'),)),'workspace_ready_0',mem('workspace_peer_load_0','workspace','workspace_peer',(E('bit_xor',S('tx'),C(64)),)),calc('shared_add_0',E('add',L('sumsq'),L('workspace_peer'),t='fp32'),('sumsq','workspace_peer'),('sumsq',))))
  for k in range(7):
   key='exchange_'+str(k);old='exchange_value_3' if k==4 else 'sumsq';op=ExchangeOperation('bpermute' if k<2 else 'dpp','sumsq',old,64,[32,16,296,260,276,78,177][k],15,{3:5,4:10}.get(k,15),False,E('bit_xor',E('mod',S('tx'),C(64)),C(32 if k==0 else 16)) if k<2 else None);syncs[key]='shuffle';exchanges[key]=(op,tuple(dict.fromkeys((old,'sumsq'))),('exchange_value_'+str(k),));root.append(key)
   if k!=3:root.append(calc('lane_add_'+str(k),E('add',L('sumsq'),L('exchange_value_'+str(k)),t='fp32'),('sumsq','exchange_value_'+str(k)),('sumsq',)))
  root.append('lane_identity_support');root.append(calc('normalize_sumsq',E('mul',L('sumsq'),C(1./N,'fp32'),t='fp32'),('sumsq',),('rrms',)));root.append(calc('add_epsilon',E('add',L('rrms'),C(1e-5,'fp32'),t='fp32'),('rrms',),('rrms',)));root.append(calc('compute_rrms',E('rsqrt',L('rrms'),t='fp32'),('rrms',),('rrms',)));syncs['output_ready']='barrier';root.append('output_ready');copy=mem('copy_shared_to_xlocal','shared_buf','x_local',(C(0),E('add',E('mul',S('cg'),C(1024)),E('mul',S('tx'),C(8)))),(E('mul',S('cg'),C(8)),),amount=16,wds=('threads','local_copy_groups'));root.append(tree('local_copy_vector','vector',(copy,),'local_copy_groups'));col=E('add',E('mul',S('og'),C(1024)),E('mul',S('tx'),C(8)));read=mem('load_weight','weight','weight_local_cast_1',(col,),amount=16,wds=('threads','output_groups'));x=E('cast',L('x_local',dt,E('add',E('mul',S('og'),C(8)),S('ov'))),t='fp32');w=E('cast',L('weight_local_cast_1',dt,S('ov')),t='fp32');expr=E('cast',E('mul',E('mul',x,L('rrms'),t='fp32'),w,t='fp32'),t=dt);value=calc('output_value',expr,('x_local','rrms','weight_local_cast_1'),('y_local_cast',),(S('ov'),),wds=('threads','output_groups','output_lanes'));vec=tree('output_lane_vector','vector',(value,),'output_lanes');store=mem('store_output','y_local_cast','y',di=(S('bx'),col),amount=16,wds=('threads','output_groups'));root.append(tree('output_group_vector','vector',(read,vec,store),'output_groups'));tree('thread_region','parallel',root,'threads')
  matches=match_helpers(ll['reachable'][0]);check('public_rsqrt_macro',len(matches)==1,'complete public SDK6value rsqrtf DAG, exact typed constants/edges/shared predicate/sole escape');match=matches[0];covered=set(match['covered_ssa']);fn=ll['reachable'][0];parts={'compute_rrms':([i for i in native if i['result'] in covered],1),'output_value':([i for i in native if i['line']>next(i['line'] for i in native if i['result']==match['output'])],width)};primitive={}
  report=prove_loop_domains(ir.native_functions[0]);weights=dict(report.block_multiplicity_envelope);latches={v.latch for v in report.loops};check('literal_native_activity',not report.diagnostics and all(type(v)==int and v>0 for v in weights.values()) and all(len(i['successors'])<=1 or i['block'] in latches for i in native),'every native conditional belongs to a proved literal latch; block multiplicities positive/known, not a data-path envelope')
  for key,(instructions,denominator) in parts.items():
   byline={str(i['line']):i for i in instructions};static=[]
   for work in nodes[key].primitive_work:
    weighted=sum(representation(byline[v.locator]['text'])[1]*weights[byline[v.locator]['block']] for v in work.source_instructions);count=sum(representation(byline[v.locator]['text'])[1] for v in work.source_instructions);check(key+'_'+work.id+'_multiplicity',work.numerator==weighted and work.actual_count==C(weighted) and work.path_policy==POLICY,'independent raw-native loop weights applied to each unique typed instruction once');static.append(replace(work,numerator=count,actual_count=C(count),path_policy='loop-free native static lane count / logical output lanes'))
   # Independent existing type/category/bijection auditor checks a control-free
   # pricing view only; the complete candidate/source CFG was matched above.
   out=check_native_work(by,{**ll,'reachable':[{**fn,'instructions':[i for i in instructions if i['opcode']!='br']}]},replace(nodes[key],primitive_work=tuple(static)),denominator);check(key+'_native_work',out['status']=='pass',str(out));primitive[key]=nodes[key].primitive_work
  execution=';'.join(sorted({v.execution_dtype for v in primitive['output_value']}));types={'output_value':(dt,dt,execution,'fp32')};lane=[i for i in native if set(i['callees'])&{'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'}];check_spec(ir,expected,controls,maths,moves,syncs,domains,deps,exchanges,lane,1,check,primitive_specs=primitive,type_specs=types);ae=check_addresses(ir);check('address_bounds',not ae,str(ae))
  adds=sum(weights[i['block']] for i in native if i['opcode']=='fadd');muls=sum(weights[i['block']] for i in native if i['opcode']=='fmul');bars=sum(weights[i['block']] for i in native if 'llvm.mxc.barrier' in i['callees']);check('native_math_counts',adds==width+7+int(not f['seed_eliminated']) and muls==width*3+3 and bars==5,'native dynamic perthread FADD='+str(adds)+' (square width-1+shared1+lane6+epsilon1), FMUL='+str(muls)+' (width squares+2width outputs+normalize1/publicrsqrt2);5CTA rounds; retained loops/unroll weighted once')
  check('resource',next(v.fact.value for v in ir.resources if v.name=='dynamic_shared_memory_bytes')==f['dynamic_shared'] and {v.id for v in ir.alignments}>={'RMS_seed_elimination','RMS_native_output_and_public_rsqrt'},'actual recorded shared resource and source/native normalization/ownership relations')
  if not errors:out=bounded(check_values,ir,N);check('actual_IR_values',out['status']=='pass',str(out))
 except Exception as ex:check('review_gap',False,type(ex).__name__+': '+str(ex))
 return EvidenceAudit('ts-c500.evidence-audit/2','partial' if errors else 'pass','independent-cooperative-rms/1','full source/native qualification, independently authored complete buffer/tree/math/typedbyte/domain/carry/collective/units specification, exclusive primitive output/rsqrt ownership, native counts and actual IR values; never assembler/Builder',tuple(lines),tuple(errors),'original128thread RMS4096/8192 FP16/BF16 only, ideal wholepublichelper and declared generic positive proxies; bounded synthetic values, not originalinput/deviceULP/FTZ/finalISA/physicalcost proof')
