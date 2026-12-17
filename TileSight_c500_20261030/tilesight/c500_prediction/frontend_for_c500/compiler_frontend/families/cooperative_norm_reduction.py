"""True row L1/L2: direct vector input, source tile/fold carries and128/256helper.

Compiler removes the zero-seed fold addition. Retain the first-value seed and
width-1 ordered additions, with complete native graph and source association.
"""
from dataclasses import replace
import re,math
from .compiled import Assembly,c,s,e,DT,need
from .cooperative_additive import allreduce
from ..norm_reduction_contract import validate_sources
from ..closed_sqrt import match_helpers
from ..parsers.value_work import demands
from ..parsers.static import split_args
from ..production_rules import CatalogReceipt,IntrinsicReceipt,COMPILER,TARGET,TYPE_RE
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir
RULE='m2.cooperative_norm_reduction/1'
def sqrt_demands(by,ll):
 matches=match_helpers(ll['reachable'][0]);need(len(matches)==1,'one complete qualified public sqrtf DAG');covered=set(matches[0]['covered_ssa']);fn=ll['reachable'][0];part={**fn,'instructions':[i for i in fn['instructions'] if i['result'] in covered]};return demands(by,{**ll,'reachable':[part]},1)[0]
def assemble(a,f):
 multi=f['multi'];tiles=f['tiles'];nt=f['threads'];width=f['width'];groups=f['groups'];dt=DT[f['dtype']];acc='tile_acc' if multi or not f['l2'] else 'acc';native=[i for fn in a.ll['reachable'] for i in fn['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];perbar=(2 if nt==128 else 4)+int(multi);need(len(bars)==perbar*tiles,'actual native unrolled barrier sites');w=a.buf('workspace') if any(b.id=='workspace' for b in a.buffers) else a.buffer('workspace',(nt,),'fp32','shared');a.buffers[a.buffers.index(w)]=replace(w,shape=(c(nt),),strides=(c(1),),byte_offset=c(0),alias_of=None,lifetime='actual reduction shared scratch, no staged input alias')
 if multi:a.sym('t','i64','root','loop');a.domain('source_tiles','root','serial','t',tiles,'source_tile_loop','true source8tile loop, explicit native full-unroll association')
 held_name=next(v['buffer'] for v in a.m['private_arrays'] if v['ctype'] in ('half_t','bfloat16_t') and 'local_cast' in v['buffer']);held=a.buffer(held_name,(8,),dt,'private');converted=a.buffer('converted',(8,),'fp32','private');a.sym('ig','i64','root','lane');a.sym('cv','i64','root','lane');a.domain('input_groups','root','vector','ig',groups,'input_uint4_groups','actual issued16byte direct input groups');a.domain('cast_lanes','root','vector','cv',8,'codec_lanes','one unique widening per loaded storage value after CSE');column=e('add',e('add',e('mul',s('t'),c(4096)) if multi else c(0),e('mul',s('ig'),c(nt*8))),e('mul',s('tx'),c(8)));read=a.move('input_to_held','x',held.id,16,('threads','input_groups'),source_indices=(s('bx'),column));cast=a.math('input_cast',e('cast',a.load(held.id,(s('cv'),)),dtype='fp32'),(held.id,),(converted.id,),domains=('threads','input_groups','cast_lanes'),dest_indices=(s('cv'),));val=a.load(converted.id,(s('cv'),));point=a.math('pointwise_work',e('mul',val,val,dtype='fp32') if f['l2'] else e('abs',val,dtype='fp32'),(converted.id,),('work',),domains=('threads','input_groups','cast_lanes'),dest_indices=(e('add',e('mul',s('ig'),c(8)),s('cv')),));vector=a.node('input_lane_vector','vector',children=(cast,point),domain='cast_lanes');body=[a.node('input_group_vector','vector',children=(read,vector),domain='input_groups')]
 body.append(a.math('seed_fold',a.load('work',(c(0),)),('work',),(acc,),domains=('threads',),role='first source zero-seed add eliminated by compiler; explicit identity assignment, positive identity proxy is not a retained FADD'))
 sc=a.scope('fold_scope','root','loop');a.sym('rv','i64',sc,'loop');a.domain('local_fold',sc,'serial','rv',width-1,'serial_private_fold','true retained ordered dependency after optimized first seed');j=e('add',s('rv'),c(1));idx=e('add',e('mul',e('bit_and',j,c(groups-1)),c(8)),e('shift_right',j,c(int(math.log2(groups)))));fold=a.math('private_add',e('add',a.load(acc),a.load('work',(idx,)),dtype='fp32'),(acc,'work'),(acc,),domains=('threads','local_fold'),scope=sc);loop=a.node('serial_private_fold','for',sc,children=(fold,),domain='local_fold');body.append(loop);a.deps.append(Dependency('private_carry','carry',fold,fold,None,loop,1,a.source_all()))
 if multi:body.append(a.sync('workspace_reuse_safe',bars[0]['line']))
 bars0=bars[int(multi):perbar];calls=[i for i in native if set(i['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}];need(len(calls)==7*tiles,'native helper full unroll association');groups0=tuple(tuple(calls[j*7+k] for j in range(tiles)) for k in range(7));body.extend(allreduce(a,acc,bars0,True,call_groups=groups0,lane_group_count=tiles,threads=nt))
 if multi or not f['l2']:
  step=a.math('update_row_sum',e('add',a.load('acc'),a.load(acc),dtype='fp32'),('acc',acc),('acc',),role='actual native tx0 row merge, canonical source serial ordering');body.append(a.node('row_leader','if',children=(step,),condition=e('eq',s('tx'),c(0),dtype='bool')))
 if multi:
  for i,n in enumerate(a.nodes):
   if n.work:
    ds=n.work.domains+('source_tiles',);a.nodes[i]=replace(n,work=replace(n.work,domains=ds,actual_executions=c(math.prod(next(d.extent.value for d in a.domains if d.id==key) for key in ds))))
  lp=a.node('source_tile_loop','for',children=tuple(body),domain='source_tiles');root=[a.math('initialize_row',c(0.,'fp32'),(),('acc',),domains=('threads',)),lp];a.deps.append(Dependency('row_carry','carry','update_row_sum','update_row_sum',None,lp,1,a.source_all()))
 else:root=([a.math('initialize_row',c(0.,'fp32'),(),('acc',),domains=('threads',))] if not f['l2'] else [])+body
 tail=[]
 if f['l2']:
  sq=a.math('output_sqrt',e('sqrt',a.load('acc'),dtype='fp32'),('acc',),('acc',),role='complete same-version public SDK sqrtf macro, never standalone kindof608 meaning');a.nodes[-1]=replace(a.nodes[-1],primitive_work=sqrt_demands(a.by,a.ll));tail.append(sq)
 tail.append(a.math('output_cast',e('cast',a.load('acc'),dtype=dt) if f['l2'] else a.load('acc'),('acc',),('out_local',),role='actual output storage precision; generic positive codec/identity proxy, not a target-fitted capacity'));tail.append(a.move('output_store','out_local','out',2 if f['l2'] else 4,dest_indices=(s('bx'),)));root.append(a.node('output_leader','if',children=tuple(tail),condition=e('eq',s('tx'),c(0),dtype='bool')))
 a.links.append(Alignment('fold_zero_seed_eliminated','proved_optimization',a.source_all(),('seed_fold','serial_private_fold'),'Source/C reduce zero+first becomes native first assignment plus width-1 FADD; true order/permutation and carry retained. Identity cost proxy separately declared.'))
 a.links.append(Alignment('norm_unroll_and_leader','multi_source_normalization',a.source_all(),tuple(n.id for n in a.nodes),'Source1/8tiles and target full unroll normalize once; final helper and row merges onlytx0; target hoists leader math after helpers, canonical source tile schedule is explicit performance projection. Source BF16/FP16 cast and output codec use positive generic proxy; not a claimed final ISA count.'))
 return a.finish((a.node('thread_region','parallel',children=tuple(root),domain='threads'),),'cooperative_norm_reduction')
def extract(bundle):
 try:data,f=validate_sources(bundle)
 except (ValueError,KeyError,StopIteration,TypeError,IndexError) as ex:
  from ..parsers.static import UnsupportedSyntax
  raise UnsupportedSyntax(str(ex)) from ex
 a=Assembly(bundle,data);ir=assemble(a,f);ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-cooperative-norm-reduction/1',rule_versions=(RULE,));by,t,m,h,ll,r=data;dt=DT[f['dtype']];features=('closed_multilayer_source','direct_vector_input','source_serial_carry','native_unroll_and_leader','128or256shared_helper','qualified_public_sqrt' if f['l2'] else 'absolute_value');sig='row-norm:'+dt+':'+str(f['threads'])+':'+str(f['tiles'])+':'+str(f['l2']);refs=a.source_all();rule=Rule('m2.cooperative_norm_reduction','1','family',SupportDomain(TARGET,(COMPILER,),(sig,),(dt,),('cta',),features),(dt,),('fp32' if not f['l2'] else dt,),'abs/square FP32 row sum, optional complete publicsqrtf then storage cast','direct uint4 input, unique codec CSE, typed shared scratch and exact XOR/native64 graph','2/3or4/5CTA rounds/tile, seven native exchanges, no participant multiplier','width-1 ordered native fold plus first assignment,1/8tile source carry and native unroll','native FP32 math and generic positive codec/address/identity proxies, complete sqrt primitive ownership',refs,'implemented');reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,sig,dt,'cta',features,refs),'family');decl={}
 for line in by['llvm'].payload.splitlines():
  found=re.match(r'declare (.*?)@([\w.$]+)\((.*)\)',line)
  if found:decl[found[2]]=(re.findall(TYPE_RE,found[1])[-1],tuple(re.match(TYPE_RE,x)[0] for x in split_args(found[3]) if x))
 intr=[]
 for symbol in sorted({c for fn in ll['reachable'] for i in fn['instructions'] for c in i['callees']}):
  need(symbol in decl,'unqualified native signature');ret,args=decl[symbol];sites=[i for fn in ll['reachable'] for i in fn['instructions'] if symbol in i['callees']];intr.append(IntrinsicReceipt(symbol,ret,args,tuple(i['id'] for i in sites),'qualified complete compiler macro; publicsqrt wholeDAG only','actual native SSA/CFG/memory/collectives retained','source1/8unroll normalized, outputleader proven','independent complete IR spec, native counts and bounded actual IR values mandatory',tuple(a.src('llvm',i['line'])[0] for i in sites)))
 validate_ir(ir);return ir,CatalogReceipt('ts-c500.production-rules/3',match,'cooperative_norm_reduction',features,(rule,),(),tuple(intr),('native arithmetic counts/codec precision/proxy pricing separated','full native structure retained; generic codec not exact ISA cost','synthetic values not originalinputs/deviceULP/FTZ/cost proof'))
