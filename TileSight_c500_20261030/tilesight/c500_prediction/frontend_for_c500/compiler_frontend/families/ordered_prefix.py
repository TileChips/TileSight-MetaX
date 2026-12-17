"""Ordered multiplicative FP32 prefix over compiled FP16 tiles.

Isolated structural rule, not a case/operator-name dispatch. Source TIR,
actual C/LLVM and host resources drive every domain, byte count and binding.
Cooperative execution stays explicit; not register spatial invariance.
"""
from dataclasses import replace
import ast,json
from .compiled import models,Assembly,c,s,e,need,SIZE,DT,product,basename
from .refinements import add_codec
from ..parsers.static import literal,call,name,UnsupportedSyntax
from ..production_rules import CatalogReceipt,IntrinsicReceipt,COMPILER,TARGET,SIGNATURES
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
RULE='m2.ordered_prefix/1'

def extract(bundle):
    data=models(bundle);by,t,m,h,ll,r=data
    public=[v for v in t['buffers'].values() if v['scope']=='global']
    need(len(public)==2 and all(v['dtype']=='float16' and len(v['shape'])==2 for v in public),'ordered prefix currently requires two FP16 rank2 public tensors')
    updates=[v for v in t['stores'] if isinstance(v.value,ast.BinOp) and isinstance(v.value.op,ast.Mult) and isinstance(v.value.left,ast.Subscript) and name(v.targets[0].value)==name(v.value.left.value)]
    need(len(updates)==1,'ordered prefix requires exactly one multiplicative accumulator update')
    need(isinstance(updates[0].value.right,ast.Subscript),'ordered prefix factor must be explicit private tile value')
    acc=name(updates[0].targets[0].value)
    initial=[v for v in t['stores'] if name(v.targets[0].value)==acc and isinstance(v.value,ast.Call) and name(v.value.func)=='T.float32' and len(v.value.args)==1 and isinstance(v.value.args[0],ast.Constant)]
    need(len(initial)==1 and initial[0].value.args[0].value==1.,'multiplicative prefix source identity must be explicit FP32 one')
    need(len(ll['reachable'])==1,'ordered prefix defined helper domain not supported')
    need(not any(isinstance(n,(ast.While,ast.Break)) for n in ast.walk(t['function'])),'unproved source prefix while/break')
    a=Assembly(bundle,data);ir=_assemble(a)
    ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-ordered-prefix-frontend/1',rule_versions=(RULE,))
    guards=[];bx=next(l['variable'] for l in t['loops'] if l.get('binding')=='blockIdx.x')
    for node in ast.walk(t['function']):
        if not isinstance(node,ast.If):continue
        test=node.test;units={l['variable'] for l in t['loops'] if l['extent']==1 and l['line']<node.lineno<=l['end_line']}
        need(isinstance(test,ast.Compare) and len(test.ops)==1 and isinstance(test.ops[0],ast.Lt) and isinstance(test.left,ast.BinOp) and isinstance(test.left.op,ast.Add) and isinstance(test.left.left,ast.Name) and test.left.left.id==bx and isinstance(test.left.right,ast.Name) and test.left.right.id in units and isinstance(test.comparators[0],ast.Constant) and test.comparators[0].value==t['grid'][0] and not node.orelse,'prefix source copy condition requires a new lowering proof')
        guards.append(Alignment('copy_bound_'+str(node.lineno),'eliminated',a.src('tir',node.lineno)+a.src('compile_input','unconditional global/shared copy')+a.src('llvm','public-copy GEP'),('global_to_shared','shared_to_global'),json.dumps({'predicate':ast.unparse(test),'bx_range':[0,t['grid'][0]-1],'unit_parallel_variables':sorted(units),'proof':'unit parallel index is zero; recorded grid equals row bound, hence predicate true for every actual CTA; retained here as eliminated source condition'},sort_keys=True)))
    need(len(guards)==2,'prefix two global copy-bound relations required')
    ir=replace(ir,alignments=ir.alignments+tuple(guards))
    features=('actual_launch','ordered_multiply_prefix','source_identity_one','cross_tile_phi','all_threads_repeat','leader_output','two_barriers_per_tile','explicit_codec')
    signature='ordered-prefix:mul:fp16/fp32';registry=RuleRegistry()
    rule=Rule('m2.ordered_prefix','1','family',SupportDomain(TARGET,(COMPILER,),(signature,),('fp16',),('cta',),features),('fp16',),('fp16',),'FP32 sequential multiply prefix with FP32 identity one and cross-tile carry; every prefix retained','actual global/shared/private/leader writeback; byte counts per true domains','two CTA barrier rounds per tile; repeat threads distinct from serial prefix','source tiles * ordered width; native dependent FMUL chain and explicit cast/codec once','scalar FP32 operations, issued bytes, collective rounds',a.source_all(),'implemented')
    registry.register(rule);match=registry.match(StructuralFeatures(TARGET,COMPILER,signature,'fp16','cta',features,a.source_all()),'family')
    native=[i for f in ll['reachable'] for i in f['instructions']];intrinsics=[];irules=[]
    semantics={'llvm.mxc.block.id.x':'CTA x index from actual grid; addresses only','llvm.mxc.thread.id.x':'thread x index and actual leader predicate','llvm.mxc.barrier':'one CTA collective round with shared release/acquire','llvm.convert.from.fp16.f32':'IEEE binary16 word promoted to FP32','llvm.mxc.gethwreg':'save declared rounding register in output codec','llvm.mxc.sethwreg':'set RN/restore matching saved state in output codec'}
    for symbol in sorted({c for i in native for c in i['callees']}):
        need(symbol in semantics and symbol in SIGNATURES,'prefix unknown intrinsic signature/semantics '+symbol)
        ret,args=SIGNATURES[symbol];sites=[i for i in native if symbol in i['callees']];refs=tuple(a.src('llvm',i['line'])[0] for i in sites)
        meaning=semantics[symbol];count='per actual CTA tile; factor conversion repeats per thread; output codec leader only; exact native sites in independent contract'
        intrinsics.append(IntrinsicReceipt(symbol,ret,args,tuple(i['id'] for i in sites),meaning,'typed state/address/collective side effects, not another semantic math charge',count,'closed ordered-prefix graph only',refs))
        irules.append(Rule('m2.prefix.'+symbol,'1','intrinsic',SupportDomain(TARGET,(COMPILER,),(symbol,),('fp16',),('cta',),('typed_signature','closed_ordered_prefix')),args or ('void',),(ret,),meaning,'typed side effects; no hidden traffic assumptions',meaning,count,'source-site then execution-domain normalization',refs,'implemented',macro_group=symbol,representation='expanded'))
    receipt=CatalogReceipt('ts-c500.production-rules/3',match,'ordered_prefix',features,(rule,),tuple(irules),tuple(intrinsics),('actual coherent source scopes only','FP16->FP32->FP16 cast and codec costs separate','finite CPU path audit plus independent native operand/address contracts required','not arbitrary prefix algorithm or BF16 expansion','no target latency inputs'))
    from ...execution_ir.validation import validate_ir
    validate_ir(ir);return ir,receipt

def _assemble(a):
    t=a.t
    updates=[x for x in t['stores'] if hasattr(x.value,'left') and name(x.targets[0].value)==name(x.value.left.value)]
    need(len(updates)==1,'one ordered multiplicative prefix recurrence');update=updates[0]
    acc=name(update.targets[0].value);tile_f32=name(update.value.right.value)
    containing=sorted([loop for loop in t['loops'] if loop['kind']=='range' and loop['line']<update.lineno<=loop['end_line']],key=lambda l:l['line'])
    need(len(containing)==2,'tile/prefix serial loops');tiles,width=[x['extent'] for x in containing]
    x,y=[k for k,b in t['buffers'].items() if b['scope']=='global']
    promote=next(st for st in t['stores'] if name(st.targets[0].value)==tile_f32 and call(st.value,'Cast'));shared=name(promote.value.args[1].value)
    out_f32=next(name(st.targets[0].value) for st in t['stores'] if basename(st.value)==acc and name(st.targets[0].value)!=acc)
    round_store=next(st for st in t['stores'] if call(st.value,'Cast') and basename(st.value.args[1])==out_f32);sharedout=name(round_store.targets[0].value)
    need(a.m['threads']==width and t['buffers'][x]['shape'][1]==tiles*width,'source scan shape/threads')
    native=[i for f in a.ll['reachable'] for i in f['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];adds=[i for i in native if i['opcode']=='fmul']
    need(len(bars)==2 and len(adds)==width and all(adds[j-1]['result'] in adds[j]['operands'] for j in range(1,width)),'compiled prefix/barrier proof')
    need(any(i['opcode']=='phi' and adds[-1]['result'] in i['operands'] for i in native),'native outer carry')
    ts=a.scope('tile_scope','root','loop');ps=a.scope('prefix_scope',ts,'loop');a.sym('tile','i64',ts,'loop');a.sym('j','i64',ps,'loop');a.sym('v','i64',ts,'lane')
    a.domain('tiles',ts,'serial','tile',tiles,'serial_tile','ordered cross-tile carry');a.domain('prefix',ps,'serial','j',width,'serial_prefix','dependent scalar steps');a.domain('phase_lanes',ts,'vector','v',width,'unrolled_conversion','every source element, native conversion lane normalization')
    # Expanded logical per-thread half tile is a proved scalarized view of the
    # MACA half[8] staging array reused over 16 groups, not physical allocation.
    half=a.buffer('tile_half_view',(width,),'fp16','private',sources=a.src('compile_input','shared_in_local_cast vector groups'))
    base=(s('bx'),e('add',e('mul',s('tile'),c(width)),s('tx')))
    body=[a.move('global_to_shared',x,shared,2,('threads','tiles'),ts,source_indices=base,dest_indices=(c(0),s('tx'))),a.sync('shared_ready',bars[0]['line'],('tiles',),ts)]
    body.append(a.move('shared_to_private',shared,half.id,width*2,('tiles','threads'),ts,source_indices=(c(0),c(0)),role='full tile read by every thread, scalarized staging view'))
    cast=a.math('promote_tile',e('cast',a.load(half.id,(s('v'),)),dtype='fp32'),(half.id,),(tile_f32,),domains=('tiles','threads','phase_lanes'),scope=ts,dest_indices=(s('v'),),role='fp16_to_fp32_native_conversion')
    body.append(a.node('promote_vector','vector',ts,children=(cast,),domain='phase_lanes'))
    a.sym('carry_value','fp32',ts,'phi')
    phi=a.node('tile_phi','phi',ts,outputs=('carry_value',),expression=Expr('phi','fp32',(c(1.,'fp32'),a.load(acc))),semantic_role='cross_tile_value_phi')
    body.insert(0,phi)
    update_id=a.math('prefix_update',e('mul',a.load(acc),a.load(tile_f32,(s('j'),)),dtype='fp32'),(acc,tile_f32),(acc,),domains=('tiles','prefix','threads'),scope=ps,dest_indices=(c(0),),role='ordered_prefix_update')
    copy=a.move('prefix_copy',acc,out_f32,4,('tiles','prefix','threads'),ps,source_indices=(c(0),),dest_indices=(s('j'),),role='every prefix value explicitly written at j')
    body.append(a.node('prefix_loop','for',ps,children=(update_id,copy),domain='prefix'))
    halfout=a.buffer('round_half_view',(width,),'fp16','private',sources=a.src('compile_input','shared_out_local_cast_1 scalarized phase'))
    rounding=a.math('round_output',e('cast',a.load(out_f32,(s('v'),)),dtype='fp16'),(out_f32,),(halfout.id,),domains=('tiles','phase_lanes'),scope=ts,dest_indices=(s('v'),),role='fp32_to_fp16_round_RN')
    support=add_codec(a,ts,('tiles',));vec=a.node('round_vector','vector',ts,children=(rounding,),domain='phase_lanes')
    body.append(a.node('thread0_output','if',ts,children=(vec,a.move('round_to_shared',halfout.id,sharedout,width*2,('tiles',),ts,dest_indices=(c(0),c(0))),support),condition=e('eq',s('tx'),c(0),dtype='bool'),semantic_role='one active thread'))
    body.extend((a.sync('output_ready',bars[1]['line'],('tiles',),ts),a.move('shared_to_global',sharedout,y,2,('tiles','threads'),ts,source_indices=(c(0),s('tx')),dest_indices=base)))
    loop=a.node('tile_loop','for',ts,children=tuple(body),domain='tiles');initial=a.math('init_carry',c(1.,'fp32'),(),(acc,),domains=('threads',),role='constant initialization')
    a.deps.extend((Dependency('prefix_recurrence','carry',update_id,update_id,'carry_value','prefix_loop',1,a.source_all()),Dependency('tile_recurrence','carry',update_id,phi,'carry_value',loop,1,a.source_all()),Dependency('prefix_value_copy','memory',update_id,copy,None,None,0,a.source_all())))
    return a.finish((a.node('thread_region','parallel',children=(initial,loop),domain='threads'),),'scan_prefix')
