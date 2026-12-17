"""Staged max/min true source tile carry and full native256lane helper graph."""
from dataclasses import replace
import re
from .compiled import Assembly,c,s,e,DT,need
from .refinements import physical_move
from .cooperative_additive import allreduce
from ..extreme_contract import validate_sources
from ..parsers.maca_expressions import copy_accesses
from ..parsers.static import split_args
from ..production_rules import CatalogReceipt,IntrinsicReceipt,COMPILER,TARGET,TYPE_RE
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir
RULE='m2.cooperative_extreme/1'
def assemble(a,f):
 dt=DT[f['dtype']];multi=f['multi'];tiles=f['tiles'];minimum=f['minimum'];fragment='tile_f32' if multi else 'x_f32';extreme='tile_acc' if multi else 'acc';native=[i for fn in a.ll['reachable'] for i in fn['instructions']];barriers=[i for i in native if 'llvm.mxc.barrier' in i['callees']];calls=[i for i in native if set(i['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}];need(len(barriers)==(6*tiles if multi else 5) and len(calls)==7*tiles,'actual fully-unrolled native collective counts')
 workspace=a.buf('workspace') if any(b.id=='workspace' for b in a.buffers) else a.buffer('workspace',(256,),'fp32','shared');a.buffers[a.buffers.index(workspace)]=replace(workspace,shape=(c(256),),strides=(c(1),),alias_of=None if multi else 'shared_buf',byte_offset=c(8192 if multi else 0),lifetime='native fixed workspace; aliases input staging only in source single tile after conversion')
 a.buffers[a.buffers.index(a.buf('shared_buf'))]=replace(a.buf('shared_buf'),byte_offset=c(0),lifetime='native shared input tile reused only after next tile barrier')
 if multi:a.sym('t','i64','root','loop');a.domain('source_tiles','root','serial','t',tiles,'source_tile_loop','real TIR/C source loop; target compiler fully unrolls8; all native sites retained')
 a.sym('i','i64','root','lane');a.domain('input_groups','root','vector','i',2,'uint4_input_groups','actual two16byte copies/thread/tile');raw=next(v for v in copy_accesses(a.by['compile_input'].payload) if v['left'] and v['right'] and v['right']['buffer']=='x' and v['left']['buffer']=='shared_buf');copy=physical_move(a,'input_to_shared','x','shared_buf',raw['right']['offset'],raw['left']['offset'],16,('threads','input_groups'),'root',raw['line']);body=[a.node('input_copy_vector','vector',children=(copy,),domain='input_groups')]
 held_name=next(v['buffer'] for v in a.m['private_arrays'] if v['ctype'] in ('half_t','bfloat16_t') and 'local_cast' in v['buffer']);held=a.buffer(held_name,(8,),dt,'private');a.sym('cg','i64','root','lane');a.sym('cv','i64','root','lane');a.domain('cast_groups','root','vector','cg',2,'cast_groups','actual two shared vector loads/thread');a.domain('cast_lanes','root','vector','cv',8,'cast_lanes','eight scalar conversions/vector');off=e('add',e('mul',s('cg'),c(2048)),e('mul',s('tx'),c(8)));read=a.move('shared_to_held','shared_buf',held.id,16,('threads','cast_groups'),source_indices=(c(0),off));cast=a.math('input_cast',e('cast',a.load(held.id,(s('cv'),)),dtype='fp32'),(held.id,),(fragment,),domains=('threads','cast_groups','cast_lanes'),dest_indices=(e('add',e('mul',s('cg'),c(8)),s('cv')),));vector=a.node('cast_lane_vector','vector',children=(cast,),domain='cast_lanes');body.append(a.node('cast_group_vector','vector',children=(read,vector),domain='cast_groups'))
 if minimum:
  a.sym('nv','i64','root','lane');a.domain('negate_lanes','root','vector','nv',16,'native_input_fneg','actual16scalar fneg/thread/source tile');neg=a.math('negate_input',e('neg',a.load(fragment,(s('nv'),)),dtype='fp32'),(fragment,),(fragment,),domains=('threads','negate_lanes'),dest_indices=(s('nv'),));body.append(a.node('negate_vector','vector',children=(neg,),domain='negate_lanes'))
 body.append(a.math('initialize_tile_extreme',Expr('negative_infinity','fp32'),(),(extreme,),domains=('threads',)));scope=a.scope('fold_scope','root','loop');a.sym('rv','i64',scope,'loop');a.domain('local_fold',scope,'serial','rv',16,'serial_private_fold','actual reordered private FP32 max chain');index=e('add',e('mul',e('bit_and',s('rv'),c(1)),c(8)),e('shift_right',s('rv'),c(1)));fold=a.math('private_max',e('max',a.load(extreme),a.load(fragment,(index,)),dtype='fp32'),(extreme,fragment),(extreme,),domains=('threads','local_fold'),scope=scope);loop=a.node('serial_private_fold','for',scope,children=(fold,),domain='local_fold');body.append(loop);a.deps.append(Dependency('private_carry','carry',fold,fold,None,loop,1,a.source_all()))
 width=6 if multi else 5;bar_groups=tuple(tuple(barriers[t*width+k] for t in range(tiles)) for k in range(width));lookup={}
 def bar(key,group):
  nid=a.sync(key,group[0]['line']);lookup[nid]=group;return nid
 if multi:body.insert(0,bar('input_reuse_safe',bar_groups[0]));bi=1
 else:bi=0
 body.append(bar('private_ready',bar_groups[bi]));groups=tuple(tuple(calls[t*7+k] for t in range(tiles)) for k in range(7));helper=allreduce(a,extreme,[g[0] for g in bar_groups[bi+1:]],True,operator='max',call_groups=groups,lane_group_count=tiles);body.extend(helper)
 for k,key in enumerate(('workspace_entry_0','workspace_ready_0','workspace_entry_1','workspace_ready_1')):lookup[key]=bar_groups[bi+1+k]
 for i,n in enumerate(a.nodes):
  if n.id in lookup:a.nodes[i]=replace(n,sources=tuple(a.src('llvm',v['line'])[0] for v in lookup[n.id]))
 leader=[]
 if minimum:leader.append(a.math('restore_minimum',e('neg',a.load(extreme),dtype='fp32'),(extreme,),(extreme,),role='actual native final fneg; only output-live lane0'))
 if multi:
  update=a.math('update_row_extreme',e('min' if minimum else 'max',a.load('acc'),a.load(extreme),dtype='fp32'),('acc',extreme),('acc',),role='source ordered row-state merge retained through native8tile unroll');leader.append(update);body.append(a.node('tile_result_leader','if',children=tuple(leader),condition=e('eq',s('tx'),c(0),dtype='bool')))
 elif leader:body.append(a.node('tile_result_leader','if',children=tuple(leader),condition=e('eq',s('tx'),c(0),dtype='bool')))
 # Normalize canonical source loop exactly once despite8 native source sites.
 if multi:
  bodyset=set()
  def walk(key):
   if key in bodyset:return
   bodyset.add(key)
   for ch in next(n for n in a.nodes if n.id==key).children:walk(ch)
  for key in body:walk(key)
  for i,n in enumerate(a.nodes):
   if n.id in bodyset and n.work:
    domains=n.work.domains+('source_tiles',);actual=c(__import__('math').prod(next(d.extent.value for d in a.domains if d.id==key) for key in domains));a.nodes[i]=replace(n,work=replace(n.work,domains=domains,actual_executions=actual))
  loop=a.node('source_tile_loop','for',children=tuple(body),domain='source_tiles');init=a.math('initialize_row_extreme',Expr('positive_infinity' if minimum else 'negative_infinity','fp32'),(),('acc',));root=[a.node('initialize_row_leader','if',children=(init,),condition=e('eq',s('tx'),c(0),dtype='bool')),loop];a.deps.append(Dependency('row_carry','carry',update,update,None,loop,1,a.source_all()))
 else:root=body
 cast=a.math('output_cast',e('cast',a.load('acc'),dtype=dt),('acc',),('out_local',),role='only native live output lane converts');store=a.move('output_store','out_local','out',2,dest_indices=(s('bx'),));root.append(a.node('output_leader','if',children=(cast,store),condition=e('eq',s('tx'),c(0),dtype='bool')))
 a.links.append(Alignment('source_native_unroll_and_liveness','multi_source_normalization',a.source_all(),tuple(n.id for n in a.nodes),'all source tile/local carries retained; '+str(tiles)+' complete native helper instances mapped to one source loop body, one work owner per execution; final butterfly/row state/restore/output only native-live at tx0; source C unused nonleader values eliminated; native final leader math may be hoisted after all helper instances, as retained in full CFG. Canonical serial source carry scheduling is an explicit performance projection, not final ISA instruction order'))
 return a.finish((a.node('thread_region','parallel',children=tuple(root),domain='threads'),),'cooperative_extreme')
def extract(bundle):
 try:data,f=validate_sources(bundle)
 except (ValueError,KeyError,StopIteration,TypeError,IndexError) as ex:
  from ..parsers.static import UnsupportedSyntax
  raise UnsupportedSyntax(str(ex)) from ex
 a=Assembly(bundle,data);ir=assemble(a,f);ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-cooperative-extreme/1',rule_versions=(RULE,));by,t,m,h,ll,r=data;features=('closed_TIR_C_native','real_tile_carry','source_negate_max_negate','shared128_64_XOR','native7call64lane','source_native_unroll','native_leader_liveness');dt=DT[f['dtype']];sig='cooperative-extreme:'+dt+':'+f['operation']+':'+str(f['tiles']);refs=a.source_all();rule=Rule('m2.cooperative_extreme','1','family',SupportDomain(TARGET,(COMPILER,),(sig,),(dt,),('cta',),features),(dt,),(dt,),'actual FP32maxnum reduction, min negates actual input and final extreme; source row carry preserved','actual input/shared/private/output vector addresses and independent workspace/alias identity','5single or6*8source tile CTA rounds;7exchange calls/tile; threads never multiply rounds','source serial tiles/privatefold/vector/threads distinct; all native unroll sites mapped once','typed scalar math, issued bytes and collective rounds',refs,'implemented');reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,sig,dt,'cta',features,refs),'family');declarations={}
 for line in by['llvm'].payload.splitlines():
  found=re.match(r'declare (.*?)@([\w.$]+)\((.*)\)',line)
  if found:
   types=re.findall(TYPE_RE,found[1]);args=split_args(found[3]) if found[3].strip() else [];declarations[found[2]]=(types[-1],tuple(re.match(TYPE_RE,x)[0] for x in args))
 intr=[]
 for symbol in sorted({c for fn in ll['reachable'] for i in fn['instructions'] for c in i['callees']}):
  need(symbol in declarations,'unknown native extreme intrinsic declaration');ret,args=declarations[symbol];sites=[i for fn in ll['reachable'] for i in fn['instructions'] if symbol in i['callees']];intr.append(IntrinsicReceipt(symbol,ret,args,tuple(i['id'] for i in sites),'qualified complete source/native macro, full typed graph retained','actual codec/address/collective effects','source loops and actual native unroll/leader participation','complete source/C/native closure plus independent IR audit mandatory',tuple(a.src('llvm',i['line'])[0] for i in sites)))
 validate_ir(ir);return ir,CatalogReceipt('ts-c500.production-rules/3',match,'cooperative_extreme',features,(rule,),(),tuple(intr),('native maxnum ignores inputNaN against numeric identity; not NaN-propagating alternate math','source tile loop/row carry kept even target fully unrolls','all native support sites/source executions normalized explicitly','positive fixed primitive proxies, no target timing fit','bounded values not originalinput or finalISA/FTZ proof'))
