"""Actual staged/slot sum and mean, with explicit typed shared/lane helper.

No case-name or archived Program dispatch. Source/native compiler contracts
and separate independent evidence/value/Program audits remain mandatory.
"""
from dataclasses import replace
import re
from .compiled import Assembly,c,s,e,DT,need
from .refinements import physical_move
from ..additive_contract import validate_sources
from ..parsers.static import split_args
from ..parsers.maca_expressions import copy_accesses
from ..production_rules import CatalogReceipt,IntrinsicReceipt,COMPILER,TARGET,TYPE_RE
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir
RULE='m2.cooperative_additive/1'

def allreduce(a,acc,bars,leader,*,operator="add",call_groups=None,lane_group_count=1,threads=256):
 """Header-backed256 reduction: two shared XOR phases, then64-lane graph."""
 native=[i for fn in a.ll['reachable'] for i in fn['instructions']];seq=[];peer=a.buffer('workspace_peer',(1,),'fp32','private');bar=iter(bars)
 need(threads in (128,256),'qualified shared/native helper thread domain')
 for k,xor in enumerate((128,64) if threads==256 else (64,)):
  seq.append(a.sync('workspace_entry_'+str(k),next(bar)['line']))
  seq.append(a.move('workspace_store_'+str(k),acc,'workspace',4,('threads',),dest_indices=(s('tx'),)))
  seq.append(a.sync('workspace_ready_'+str(k),next(bar)['line']))
  seq.append(a.move('workspace_peer_load_'+str(k),'workspace',peer.id,4,('threads',),source_indices=(e('bit_xor',s('tx'),c(xor)),)))
  seq.append(a.math('shared_add_'+str(k),e(operator,a.load(acc),a.load(peer.id),dtype='fp32'),(acc,peer.id),(acc,),domains=('threads',),role='actual shared AllReduce butterfly XOR'+str(xor)))
 groups=call_groups or tuple((i,) for i in native if set(i['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'});need(len(groups)==7 and all(len(g)==lane_group_count for g in groups),'256thread helper seven-call expansion/unroll association');calls=[g[0] for g in groups]
 for k,ins in enumerate(calls):
  buf=a.buffer('exchange_value_'+str(k),(1,),'fp32','private',sources=a.src('llvm',ins['line']));old='exchange_value_3' if k==4 else acc
  if k<2:op=ExchangeOperation('bpermute',acc,old,64,32 if k==0 else 16,15,15,False,e('bit_xor',e('mod',s('tx'),c(64)),c(32 if k==0 else 16)))
  else:op=ExchangeOperation('dpp',acc,old,64,{2:296,3:260,4:276,5:78,6:177}[k],15,{3:5,4:10}.get(k,15),False)
  need(('llvm.mxc.bsm.bpermute' in ins['callees']) if k<2 else 'llvm.mxc.update.shfl.i32' in ins['callees'],'native permutation order')
  if k>=2:
   args=split_args(re.search(r'@llvm.mxc.update.shfl.i32\((.*)\)',ins['text'])[1]);need(tuple(int(x.split()[-1]) for x in args[2:5])==(op.control,op.row_mask,op.bank_mask) and args[5].endswith('false'),'native complete DPP controls')
  seq.append(a.node('exchange_'+str(k),'sync',sources=tuple(a.src('llvm',i['line'])[0] for i in groups[k])+a.src('tl_common_header','XOR immediate routing'),buffer_reads=tuple(dict.fromkeys((old,acc))),buffer_writes=(buf.id,),exchange=op,sync=SyncSpec('shuffle','native64',('threads',),'typed bit-preserving lane exchange'),work=a.work(1,'exchange_rounds'),semantic_role='one native exchange call, not256 serial barriers'))
  if k==3:continue
  step=a.math('lane_add_'+str(k),e(operator,a.load(acc),a.load(buf.id),dtype='fp32'),(acc,buf.id),(acc,),domains=() if leader and k==6 else ('threads',),role='last source helper math is native-live only at output leader' if leader and k==6 else 'actual retained native FP32 butterfly '+operator)
  if leader and k==6:step=a.node('last_add_leader','if',children=(step,),condition=e('eq',s('tx'),c(0),dtype='bool'))
  seq.append(step)
 need(operator in ('add','max','min'),'registered cooperative helper math only')
 lane=[i for i in native if set(i['callees'])&{'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'}];need(len(lane)%lane_group_count==0,'lane-id site/unroll normalization');token=a.buffer('lane_identity_token',(1,),'i32','private');seq.append(a.node('lane_identity_support','macro',buffer_writes=(token.id,),sources=tuple(a.src('llvm',i['line'])[0] for i in lane),native_support=NativeSupport('lane_identity',tuple(i['id'] for i in lane),len(lane)//lane_group_count,'per participating thread, actual retained native lane helpers'+('' if lane_group_count==1 else '; '+str(len(lane))+' source sites / '+str(lane_group_count)+' fully-unrolled source tiles'),'c500.native_laneid.fp32_proxy/1',('read physical active lane identity',)),work=a.work(len(lane)//lane_group_count,'scalar_evaluations',('threads',))))
 return seq

def assemble(a,f):
 slots=f['slots'];dt=DT[f['dtype']];native=[i for fn in a.ll['reachable'] for i in fn['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];need(len(bars)==f['native_barriers'],'native CTA barrier count conflict');seq=[]
 workspace=a.buf('workspace') if any(b.id=='workspace' for b in a.buffers) else a.buffer('workspace',(256,),'fp32','shared');a.buffers[a.buffers.index(workspace)]=replace(workspace,shape=(c(256),),strides=(c(1),),alias_of=None if slots else 'shared_buf',byte_offset=c(0),lifetime='shared reduction scratch after private input conversion/fold')
 if slots:
  held_name=next(v['buffer'] for v in a.m['private_arrays'] if v['ctype'] in ('half_t','bfloat16_t'));held=a.buffer(held_name,(8,),dt,'private');converted=a.buffer('converted',(8,),'fp32','private');a.sym('slot','i64','root','lane');a.domain('slots','root','vector','slot',8,'eight_per_thread_slots','actual source slots, independent carried chains');init=a.math('initialize_slots',c(0.,'fp32'),(),('acc',),domains=('threads','slots'),dest_indices=(s('slot'),));seq.append(a.node('initialize_slot_vector','vector',children=(init,),domain='slots'))
  scope=a.scope('input_scope','root','loop');a.sym('k','i64',scope,'loop');a.domain('input_tiles',scope,'serial','k',f['source_tiles'],'serial_input_tiles','real serial input tiles, native induction/unroll retained');base=(s('bx'),e('add',e('mul',s('k'),c(2048)),e('mul',s('tx'),c(8))))
  load=a.move('next_input_tile','x',held.id,16,('threads','input_tiles'),scope,source_indices=base)
  cast=a.math('input_cast',e('cast',a.load(held.id,(s('slot'),)),dtype='fp32'),(held.id,),(converted.id,),domains=('threads','slots','input_tiles'),scope=scope,dest_indices=(s('slot'),))
  add=a.math('slot_add',e('add',a.load('acc',(s('slot'),)),a.load(converted.id,(s('slot'),)),dtype='fp32'),('acc',converted.id),('acc',),domains=('threads','slots','input_tiles'),scope=scope,dest_indices=(s('slot'),));vec=a.node('input_slot_vector','vector',scope,children=(cast,add),domain='slots');loop=a.node('serial_input_tiles','for',scope,children=(load,vec),domain='input_tiles');seq.append(loop);a.deps.append(Dependency('slot_carry','carry',add,add,None,loop,1,a.source_all()));fold_source='acc';acc='lane';fold_width=8;index=s('rv')
 else:
  a.buffers[a.buffers.index(a.buf('shared_buf'))]=replace(a.buf('shared_buf'),byte_offset=c(0),lifetime='input staging; becomes reduction workspace only after all conversion/fold completes')
  accesses=copy_accesses(a.by['compile_input'].payload);raw=next(v for v in accesses if v['right'] and v['left'] and v['right']['buffer']=='x' and v['left']['buffer']=='shared_buf');a.sym('i','i64','root','lane');a.domain('input_groups','root','vector','i',2,'uint4_input_groups','two actual16byte source copies/thread');copy=physical_move(a,'input_to_shared','x','shared_buf',raw['right']['offset'],raw['left']['offset'],16,('threads','input_groups'),'root',raw['line']);seq.append(a.node('input_copy_vector','vector',children=(copy,),domain='input_groups'))
  held_name=next(v['buffer'] for v in a.m['private_arrays'] if v['ctype'] in ('half_t','bfloat16_t') and 'local_cast' in v['buffer']);held=a.buffer(held_name,(8,),dt,'private');a.sym('cg','i64','root','lane');a.sym('cv','i64','root','lane');a.domain('cast_groups','root','vector','cg',2,'cast_groups','actual native two shared vector loads/thread');a.domain('cast_lanes','root','vector','cv',8,'cast_lanes','actual8scalar conversions/vector');off=e('add',e('mul',s('cg'),c(2048)),e('mul',s('tx'),c(8)));read=a.move('shared_to_held','shared_buf',held.id,16,('threads','cast_groups'),source_indices=(c(0),off));cast=a.math('shared_input_cast',e('cast',a.load(held.id,(s('cv'),)),dtype='fp32'),(held.id,),('x_f32',),domains=('threads','cast_groups','cast_lanes'),dest_indices=(e('add',e('mul',s('cg'),c(8)),s('cv')),));v=a.node('cast_lane_vector','vector',children=(cast,),domain='cast_lanes');seq.append(a.node('cast_group_vector','vector',children=(read,v),domain='cast_groups'));fold_source='x_f32';acc='acc';fold_width=16;index=e('add',e('mul',e('bit_and',s('rv'),c(1)),c(8)),e('shift_right',s('rv'),c(1)))
 seq.append(a.math('initialize_local_fold',c(0.,'fp32'),(),(acc,),domains=('threads',)));scope=a.scope('fold_scope','root','loop');a.sym('rv','i64',scope,'loop');a.domain('local_fold',scope,'serial','rv',fold_width,'serial_private_fold','actual source RV order/FP32 dependency chain');fold=a.math('private_add',e('add',a.load(acc),a.load(fold_source,(index,)),dtype='fp32'),(acc,fold_source),(acc,),domains=('threads','local_fold'),scope=scope);loop=a.node('serial_private_fold','for',scope,children=(fold,),domain='local_fold');seq.append(loop);a.deps.append(Dependency('private_carry','carry',fold,fold,None,loop,1,a.source_all()))
 if slots:
  seq.append(a.math('initialize_red',c(0.,'fp32'),(),('red',),domains=('threads',)));seq.append(a.math('lane_to_red',e('add',a.load('red'),a.load('lane'),dtype='fp32'),('red','lane'),('red',),domains=('threads',)));acc='red'
 else:seq.append(a.sync('private_ready',bars[0]['line']));bars=bars[1:]
 seq.extend(allreduce(a,acc,bars,not slots));rounded=a.buf('out_local') if not slots else a.buffer('rounded_output',(1,),dt,'private');tail=[]
 if f['mean']:
  tail.append(a.math('mean_scale',e('mul',a.load(acc),c(1./f['columns'],'fp32'),dtype='fp32'),(acc,),(acc,),domains=('threads',) if slots else (),role='source divide by power-of-two N is actual native exact reciprocal multiply'));a.links.append(Alignment('mean_division_lowered','proved_optimization',a.source_all(),('mean_scale',),'N='+str(f['columns'])+' is positive power2; actual native multiply by exact reciprocal, not a target-fitted scale'))
 tail.append(a.math('output_cast',e('cast',a.load(acc),dtype=dt),(acc,),(rounded.id,),domains=('threads',) if slots else (),role='native output conversion, only live output participants'));tail.append(a.move('output_store',rounded.id,'out',2,('threads',) if slots else (),dest_indices=(s('bx'),)))
 if slots:seq.extend(tail)
 else:seq.append(a.node('output_leader','if',children=tuple(tail),condition=e('eq',s('tx'),c(0),dtype='bool')));a.links.append(Alignment('dead_nonleader_final_values','eliminated',a.source_all(),('last_add_leader','output_leader'),'actual LLVM final butterfly add/normalization/output conversion live only within tx0 output branch; other source C result values dead'))
 root=a.node('thread_region','parallel',children=tuple(seq),domain='threads');return a.finish((root,),'cooperative_additive')

def extract(bundle):
 try:data,f=validate_sources(bundle)
 except (ValueError,KeyError,StopIteration,TypeError,IndexError) as ex:
  from ..parsers.static import UnsupportedSyntax
  raise UnsupportedSyntax(str(ex)) from ex
 a=Assembly(bundle,data);ir=assemble(a,f);ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-cooperative-additive/1',rule_versions=(RULE,));by,t,m,h,ll,r=data;features=('closed_actual_TIR_and_C','typed_native_macro_graph','true_private_carry','two_shared_XOR_phases','seven_native_lane_calls','actual_output_activity');dt=DT[f['dtype']];sig='cooperative-additive:'+dt+':'+('slots' if f['slots'] else 'staged')+':'+f['operation'];refs=a.source_all();rule=Rule('m2.cooperative_additive','1','family',SupportDomain(TARGET,(COMPILER,),(sig,),(dt,),('cta',),features),(dt,),(dt,),'FP32sum, optional exact power2 mean; true slot/private carry and native shared/lane butterfly','actual issued vector input/shared/private/output bytes and staged/workspace lifetime alias','4or5actual CTA rounds; native seven-call shuffle graph distinct from participant count','each explicit serial/vector/thread domain once; final native leader elimination explicit','scalar evaluations, conversion macros, issued bytes and collective rounds',refs,'implemented');reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,sig,dt,'cta',features,refs),'family');declarations={}
 for line in by['llvm'].payload.splitlines():
  found=re.match(r'declare (.*?)@([\w.$]+)\((.*)\)',line)
  if found:
   types=re.findall(TYPE_RE,found[1]);args=split_args(found[3]) if found[3].strip() else [];declarations[found[2]]=(types[-1],tuple(re.match(TYPE_RE,x)[0] for x in args))
 intr=[]
 for symbol in sorted({c for fn in ll['reachable'] for i in fn['instructions'] for c in i['callees']}):
  need(symbol in declarations,'unknown native additive intrinsic declaration');ret,args=declarations[symbol];sites=[i for fn in ll['reachable'] for i in fn['instructions'] if symbol in i['callees']];intr.append(IntrinsicReceipt(symbol,ret,args,tuple(i['id'] for i in sites),'qualified complete compiler source/native macro, typed SSA/CFG retained','actual codec/address/collective effects','actual source domains and native output activity','full source/C/native contract and independent IR structure/value audit',tuple(a.src('llvm',i['line'])[0] for i in sites)))
 validate_ir(ir);return ir,CatalogReceipt('ts-c500.production-rules/3',match,'cooperative_additive',features,(rule,),(),tuple(intr),('actual math source identity/serial carry retained','codec internal packing covered once','native lane-id support positive separate proxy','bounded synthetic reference not original input/device ISA/FTZ/physical cost proof'))
