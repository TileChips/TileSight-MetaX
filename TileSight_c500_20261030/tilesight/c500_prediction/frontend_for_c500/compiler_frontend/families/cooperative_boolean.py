"""True 256thread nonzero predicate + max/min of FP32 0/1 + i8 output.

The BF16 source cast is retained in the value expression, while its eliminated
native conversion is not billed; integer signmask/zero-test/select own work.
"""
from dataclasses import replace
import re,math
from .compiled import Assembly,c,s,e,DT,need
from .refinements import physical_move
from .cooperative_additive import allreduce
from ..boolean_contract import validate_sources
from ..parsers.maca_expressions import copy_accesses
from ..parsers.static import split_args
from ..production_rules import CatalogReceipt,IntrinsicReceipt,COMPILER,TARGET,TYPE_RE
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir
RULE='m2.cooperative_boolean/1'
def predicate_work(a,f):
 native=[i for fn in a.ll['reachable'] for i in fn['instructions']];first=min(i['line'] for i in native if (i['opcode']=='fadd' if f['operation']=='add' else bool(set(i['callees'])&{'llvm.maxnum.f32','llvm.minnum.f32'})));prefix=[i for i in native if i['line']<first]
 if f['dtype']=='float16':groups=(('native_llvm_convert_from_fp16_f32','fp32',[i for i in prefix if 'llvm.convert.from.fp16.f32' in i['callees']]),('native_compare','fp32',[i for i in prefix if i['opcode']=='fcmp']))
 else:groups=(('native_and','i16',[i for i in prefix if i['opcode']=='and' and i['representation_type']=='i16']),('native_icmp','i16',[i for i in prefix if i['opcode']=='icmp' and re.search(r'icmp (?:eq|ne) i16 ',i['text'])]))
 groups+= (('native_select','fp32',[i for i in prefix if i['opcode']=='select' and re.search(r'(?:^| = )select (?:contract )?i1 [^,]+, float ',i['text'])]),);work=[]
 for key,dt,sites in groups:
  need(len(sites)==16,'exact predicate primitive sites missing '+key);work.append(PrimitiveWork('predicate.'+key,key,dt,'fp32','cuda',len(sites),16,'scalar_instruction_equivalent',tuple(a.src('llvm',i['line'])[0] for i in sites),'one complete input nonzero->FP32 0/1 compiler macro; codec/mask/compare/select uniquely owned','per-entered-source-tile16native predicate sites /16 per-thread logical values',c(len(sites)),0.))
 return tuple(work)
def assemble(a,f):
 dt=DT[f['dtype']];multi=f['multi'];extreme='tile_acc' if multi else 'result';native=[i for fn in a.ll['reachable'] for i in fn['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];need(len(bars)==f['native_barrier_sites'],'actual native barrier site domain');workspace=a.buf('workspace') if any(b.id=='workspace' for b in a.buffers) else a.buffer('workspace',(256,),'fp32','shared');a.buffers[a.buffers.index(workspace)]=replace(workspace,shape=(c(256),),strides=(c(1),),alias_of=None if multi else 'shared_buf',byte_offset=c(8192 if multi else 0),lifetime='compiled reduction workspace, separate from next input tile whenmulti');a.buffers[a.buffers.index(a.buf('shared_buf'))]=replace(a.buf('shared_buf'),byte_offset=c(0),lifetime='actual staged input, reuse protected by source tile barrier')
 if multi:a.sym('t','i64','root','loop');a.domain('source_tiles','root','serial','t',8,'source_tile_loop','actual source/native serial8tile loop, carried row predicate reduction')
 a.sym('i','i64','root','lane');a.domain('input_groups','root','vector','i',2,'input_uint4_groups','actual two16byte input loads/thread/tile');raw=next(v for v in copy_accesses(a.by['compile_input'].payload) if v['left'] and v['right'] and v['right']['buffer']=='x' and v['left']['buffer']=='shared_buf');load=physical_move(a,'input_to_shared','x','shared_buf',raw['right']['offset'],raw['left']['offset'],16,('threads','input_groups'),'root',raw['line']);body=[a.node('input_copy_vector','vector',children=(load,),domain='input_groups')];bi=0
 if multi:body.insert(0,a.sync('input_reuse_safe',bars[0]['line']));bi=1
 body.append(a.sync('input_ready',bars[bi]['line']));bi+=1
 held=a.buffer('predicate_input',(1,),dt,'private');a.sym('pv','i64','root','lane');a.domain('predicate_lanes','root','vector','pv',16,'strided_predicate_lanes','native shared element pv*256+tx, not packed cast layout');index=e('add',e('mul',s('pv'),c(256)),s('tx'));read=a.move('predicate_read','shared_buf',held.id,2,('threads','predicate_lanes'),source_indices=(c(0),index));expr=e('select',e('ne',e('cast',a.load(held.id),dtype='fp32'),c(0.,'fp32'),dtype='bool'),c(1.,'fp32'),c(0.,'fp32'),dtype='fp32');value=a.math('predicate_value',expr,(held.id,),('bool_vals',),domains=('threads','predicate_lanes'),dest_indices=(s('pv'),),role='true source cast/nonzero/select value; exact native primitive graph uniquely owns cost');work=predicate_work(a,f);n=a.nodes[-1];a.nodes[-1]=replace(n,primitive_work=work,types=MathTypes('fp32','fp32','typed native mask/icmp/select or convert/fcmp/select; seePrimitiveWork',';'.join(sorted({v.execution_dtype for v in work})),'fp32','source value semantics and exact native operation precisions separated'),sources=n.sources+tuple(v for w in work for v in w.source_instructions));body.append(a.node('predicate_vector','vector',children=(read,value),domain='predicate_lanes'))
 body.append(a.math('initialize_tile_extreme',Expr('positive_infinity' if f['all'] else 'negative_infinity','fp32'),(),(extreme,),domains=('threads',)));scope=a.scope('fold_scope','root','loop');a.sym('rv','i64',scope,'loop');a.domain('local_fold',scope,'serial','rv',16,'serial_boolean_reduce','actual native ordered sixteen private predicate values');fold=a.math('private_reduce',e(f['operation'],a.load(extreme),a.load('bool_vals',(s('rv'),)),dtype='fp32'),(extreme,'bool_vals'),(extreme,),domains=('threads','local_fold'),scope=scope);loop=a.node('serial_private_fold','for',scope,children=(fold,),domain='local_fold');body.append(loop);a.deps.append(Dependency('private_carry','carry',fold,fold,None,loop,1,a.source_all()));body.append(a.sync('private_ready',bars[bi]['line']));bi+=1
 body.extend(allreduce(a,extreme,bars[bi:],not multi,operator=f['operation']))
 if multi:body.append(a.math('update_row_extreme',e(f['operation'],a.load('acc'),a.load(extreme),dtype='fp32'),('acc',extreme),('acc',),domains=('threads',),role='native float loop phi requires carried row reduction on all256threads'))
 if multi:
  bodyset=set()
  def walk(key):
   if key in bodyset:return
   bodyset.add(key)
   for child in next(n for n in a.nodes if n.id==key).children:walk(child)
  for key in body:walk(key)
  for i,n in enumerate(a.nodes):
   if n.id in bodyset and n.work:
    domains=n.work.domains+('source_tiles',);a.nodes[i]=replace(n,work=replace(n.work,domains=domains,actual_executions=c(math.prod(next(d.extent.value for d in a.domains if d.id==key) for key in domains))))
  loop=a.node('source_tile_loop','for',children=tuple(body),domain='source_tiles');init=a.math('initialize_row_extreme',c(1. if f['all'] else 0.,'fp32'),(),('acc',),domains=('threads',));root=[init,loop];a.deps.append(Dependency('row_carry','carry','update_row_extreme','update_row_extreme',None,loop,1,a.source_all()));result='acc'
 else:root=body;result=extreme
 flag=a.buffer('output_flag',(1,),'bool','private');test=a.math('output_test',e('gt',a.load(result),c(.5,'fp32'),dtype='bool'),(result,),(flag.id,),role='native FP32 >0.5 result predicate, tx0only');n=a.nodes[-1];a.nodes[-1]=replace(n,types=replace(n.types,execution_work='fp32',llvm_representation='fcmp float -> i1'));cast=a.math('output_cast',e('cast',a.load(flag.id),dtype='i8'),(flag.id,),('out_local',),role='native i1->i8 zext, actual signed-byte storage');store=a.move('output_store','out_local','out',1,dest_indices=(s('bx'),));root.append(a.node('output_leader','if',children=(test,cast,store),condition=e('eq',s('tx'),c(0),dtype='bool')))
 a.links.append(Alignment('predicate_native_lowering','expanded',a.source_all(),('predicate_value',),'source mathematical FP32 cast/neq/select retained. FP16 LLVM16convert+16fcmp+16select; BF16 LLVM removes widening and uses16signmask32767+16i16zero-tests+16select with reversed predicate arms. Exactly one primitive owner, no duplicate eliminated conversion charge.'))
 a.links.append(Alignment('boolean_loop_and_activity','multi_source_normalization',a.source_all(),tuple(n.id for n in a.nodes),'single tile last helper merge onlytx0; multi source/native fixed8tile loop carries FP32row state and last helper merge on all256threads. Source/native barriers6or7*8; native site count not another serial multiplier.'))
 return a.finish((a.node('thread_region','parallel',children=tuple(root),domain='threads'),),'cooperative_boolean')
def extract(bundle):
 try:data,f=validate_sources(bundle)
 except (ValueError,KeyError,StopIteration,TypeError,IndexError) as ex:
  from ..parsers.static import UnsupportedSyntax
  raise UnsupportedSyntax(str(ex)) from ex
 a=Assembly(bundle,data);ir=assemble(a,f);ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-cooperative-boolean/1',rule_versions=(RULE,));by,t,m,h,ll,r=data;dt=DT[f['dtype']];features=('closed_TIR_C_native','nonzero_F32_0_1','actual_native_predicate_primitives','signed_byte_output','native_loop_phi_activity','typed_shared_native64_helper','no_codec_doublecharge');sig='cooperative-boolean:'+dt+':'+f['operation']+':'+str(f['tiles']);refs=a.source_all();rule=Rule('m2.cooperative_boolean','1','family',SupportDomain(TARGET,(COMPILER,),(sig,),(dt,),('cta',),features),(dt,),('i8',),'actual input !=0 includingNaN, FP32zero/one max/min, >0.5 then i8 output','actual uint4 input, strided scalar shared predicate read, explicit helper workspace and outputbyte','sixsingle or7*8source tile rounds, seven64lane native exchanges/source tile','FP16codec versus BF16integer signmask predicate from actual nativegraph; source logical lanes and serial loops once','native scalar instruction equivalents, issued bytes, collective rounds',refs,'implemented');reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,sig,dt,'cta',features,refs),'family');declarations={}
 for line in by['llvm'].payload.splitlines():
  found=re.match(r'declare (.*?)@([\w.$]+)\((.*)\)',line)
  if found:
   types=re.findall(TYPE_RE,found[1]);args=split_args(found[3]) if found[3].strip() else [];declarations[found[2]]=(types[-1],tuple(re.match(TYPE_RE,x)[0] for x in args))
 intr=[]
 for symbol in sorted({c for fn in ll['reachable'] for i in fn['instructions'] for c in i['callees']}):
  need(symbol in declarations,'unknown boolean native intrinsic declaration');ret,args=declarations[symbol];sites=[i for fn in ll['reachable'] for i in fn['instructions'] if symbol in i['callees']];intr.append(IntrinsicReceipt(symbol,ret,args,tuple(i['id'] for i in sites),'qualified complete boolean source/native macro; target types and predicate primitive sources retained','actual codec/address/collective effects','literal source/native loop8 and actual output leader versus carried allthreadactivity','complete source/C/native contract AND independent IR/predicate/count/value audit required',tuple(a.src('llvm',i['line'])[0] for i in sites)))
 validate_ir(ir);return ir,CatalogReceipt('ts-c500.production-rules/3',match,'cooperative_boolean',features,(rule,),(),tuple(intr),('source FP32predicate math distinct from BF16i16representation and FP32pricing','eliminated BF16 cast not billed','0/1 float reducer not a guessed integeralgorithm','actual native phi/allthreadactivity on multi, outputonlyleader','synthetic values not originalinput/deviceISA/FTZ/cost proof'))
