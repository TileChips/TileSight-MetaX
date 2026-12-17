"""Actual BF16 ordered add/multiply prefix, explicit format work ownership."""
from dataclasses import replace
import ast,json,collections,re
from .compiled import models,Assembly,c,s,e,need,SIZE,DT,product,basename
from ..parsers.static import call,name,UnsupportedSyntax,split_args
from ..llvm_value_audit import syntax_typed,FLAGS
from ..production_rules import CatalogReceipt,IntrinsicReceipt,COMPILER,TARGET,SIGNATURES
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
RULE='m2.bf16_prefix/1'

# Same declared FP32-equivalent native-instruction proxy as fixed M2; no
# measured throughput/cost introduced. Bitcast is representation, not work.
PRICING={k:'native_'+k for k in ('trunc','zext','shl','lshr','and','or','add','select')}
PRICING['fcmp']='native_compare'

def _phase_sites(ll,operations):
    ins=ll['reachable'][0]['instructions'];defs={i['result']:i for i in ins if i['result']};cut={i['result'] for i in operations}
    def backwards(seeds):
        out=set();todo=list(seeds)
        while todo:
            k=todo.pop().removeprefix('%')
            if k in out or k in cut:continue
            need(k in defs,'format producer outside selected core')
            out.add(k);i=defs[k]
            if i['opcode']!='load':todo.extend(x for x in i['operands'] if x in defs)
        return out
    input_sites=backwards([i['operands'][1] for i in operations]);output_seeds=[]
    for i in ins:
        if i['opcode']=='store' and i['block']!=operations[0]['block'] and 'ptr addrspace(3)' in i['text']:
            aa=split_args(FLAGS.sub('',i['text'])[len('store '):]);_,v=syntax_typed(aa[0]);output_seeds.append(v)
    need(output_seeds,'BF16 output shared format phase missing')
    return input_sites,backwards(output_seeds)

def _work(a,sites,width,phase):
    defs={i['result']:i for f in a.ll['reachable'] for i in f['instructions'] if i['result']};groups=collections.defaultdict(list)
    for ident in sorted(sites):
        i=defs[ident];op=i['opcode']
        if op in ('load','bitcast'):continue
        need(op in PRICING,'BF16 format work requires new opcode rule '+op)
        dt='fp32' if op in ('fcmp','select') else next((v for v in ('i64','i32','i16') if re.search(r'\b'+v+r'\b',i['representation_type'])),None)
        need(dt is not None,'format execution type missing')
        groups[PRICING[op],dt].append(i)
    result=[]
    for number,((kind,dt),items) in enumerate(sorted(groups.items())):
        refs=tuple(a.src('llvm',i['line'])[0] for i in items)
        result.append(PrimitiveWork('bf16_'+phase+'_'+str(number),kind,dt,'fp32','cuda',len(items),width,'scalar_instruction_equivalent',refs,'unique '+phase+' BF16 format bits, not integer algorithm math or another cast charge','known per-thread input/leader-only output macro domain; native CSE counted once',c(len(items)),0.))
    need(result,'empty BF16 format work cannot be priced zero');return tuple(result)

def extract(bundle):
    data=models(bundle);by,t,m,h,ll,r=data;pub=[b for b in t['buffers'].values() if b['scope']=='global']
    need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and '"target-cpu"="xcore1000"' in by['llvm'].payload and 'xcore1000' in str(by['compile_records'].payload),'BF16 prefix target/compiler domain')
    need(len(pub)==2 and all(b['dtype']=='bfloat16' and len(b['shape'])==2 for b in pub),'BF16 prefix public signature')
    updates=[st for st in t['stores'] if isinstance(st.value,ast.BinOp) and isinstance(st.value.op,(ast.Add,ast.Mult)) and isinstance(st.value.left,ast.Subscript) and isinstance(st.value.right,ast.Subscript) and name(st.targets[0].value)==name(st.value.left.value)]
    need(len(updates)==1,'one BF16 ordered prefix recurrence');operation='mul' if isinstance(updates[0].value.op,ast.Mult) else 'add';identity=1. if operation=='mul' else 0.
    acc=name(updates[0].targets[0].value);initial=[st for st in t['stores'] if name(st.targets[0].value)==acc and call(st.value,'float32')]
    need(len(initial)==1 and initial[0].value.args[0].value==identity,'source BF16 prefix identity differs')
    need(not any(call(v,'reduce') or call(v,'gemm') or call(v,'loop_break') for v in t['calls']),'BF16 prefix is not a reduction/MMA/search macro')
    a=Assembly(bundle,data);ir=_assemble(a,operation,identity);ops=[i for f in ll['reachable'] for i in f['instructions'] if i['opcode']==('fmul' if operation=='mul' else 'fadd')];width=m['threads'];input_sites,output_sites=_phase_sites(ll,ops)
    nodes=[]
    for n in ir.nodes:
        if n.id in ('promote_tile','round_output'):
            sites=input_sites if n.id=='promote_tile' else output_sites;work=_work(a,sites,width,'input' if n.id=='promote_tile' else 'output')
            n=replace(n,primitive_work=work,types=MathTypes(n.expression.dtype,a.buf(n.destination_address.buffer).storage_dtype,'exact BF16 bit expansion/RNE/canonical-NaN/packing SSA retained','format integer/FP32 comparison','fp32 proxy','BF16 numerical cast is value semantics; only unique native non-bitcast format operations priced'))
        nodes.append(n)
    guards=[];bx=next(l['variable'] for l in t['loops'] if l.get('binding')=='blockIdx.x')
    for n in ast.walk(t['function']):
        if not isinstance(n,ast.If):continue
        test=n.test;units={l['variable'] for l in t['loops'] if l['extent']==1 and l['line']<n.lineno<=l['end_line']}
        need(isinstance(test,ast.Compare) and isinstance(test.left,ast.BinOp) and isinstance(test.left.op,ast.Add) and isinstance(test.left.left,ast.Name) and test.left.left.id==bx and isinstance(test.left.right,ast.Name) and test.left.right.id in units and isinstance(test.ops[0],ast.Lt) and test.comparators[0].value==t['grid'][0] and not n.orelse,'BF16 source copy guard requires a new proof')
        guards.append(Alignment('copy_bound_'+str(n.lineno),'eliminated',a.src('tir',n.lineno)+a.source_all(),('global_to_shared','shared_to_global'),json.dumps({'predicate':ast.unparse(test),'bx_range':[0,t['grid'][0]-1],'unit_parallel_variables':sorted(units),'proof':'unit row index zero and actual grid equals row bound'},sort_keys=True)))
    need(len(guards)==2,'BF16 source copy guard coverage')
    ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-bf16-prefix-frontend/1',rule_versions=(RULE,),nodes=tuple(nodes),alignments=ir.alignments+tuple(guards))
    features=('actual_launch','BF16_16bit_storage','FP32_ordered_'+operation,'cross_tile_phi','all_threads_repeat','leader_only_RNE','two_barriers','unique_format_work');signature='bf16-prefix:'+operation;registry=RuleRegistry()
    rule=Rule('m2.bf16_prefix','1','family',SupportDomain(TARGET,(COMPILER,),(signature,),('bf16',),('cta',),features),('bf16',),('bf16',),'FP32 ordered '+operation+' with explicit source identity, BF16 bit-exact extension and native canonical-NaN/RNE','global/shared/private exact phases and byte widths','all-thread prefix and two collective rounds per tile; one output leader','full source domains; format native SSA demand per thread/leader normalized by 128 source lanes','positive fixed FP32-equivalent proxy, no final ISA or hardware cost proof',a.source_all(),'implemented')
    registry.register(rule);match=registry.match(StructuralFeatures(TARGET,COMPILER,signature,'bf16','cta',features,a.source_all()),'family')
    native=[i for f in ll['reachable'] for i in f['instructions']];intrinsics=[];irules=[]
    meanings={'llvm.mxc.block.id.x':'CTA x used only in proved public address','llvm.mxc.thread.id.x':'thread x public addressing and actual output leader','llvm.mxc.barrier':'CTA rendezvous with release/acquire fences'}
    for symbol in sorted({c for i in native for c in i['callees']}):
        need(symbol in meanings and symbol in SIGNATURES,'BF16 prefix unsupported helper '+symbol)
        ret,args=SIGNATURES[symbol];sites=[i for i in native if symbol in i['callees']];refs=tuple(a.src('llvm',i['line'])[0] for i in sites)
        intrinsics.append(IntrinsicReceipt(symbol,ret,args,tuple(i['id'] for i in sites),meanings[symbol],'only declared coordinate or collective side effects','actual tile domain; barrier not multiplied by threads','closed five-block prefix only',refs))
        irules.append(Rule('m2.bf16_prefix.'+symbol,'1','intrinsic',SupportDomain(TARGET,(COMPILER,),(symbol,),('bf16',),('cta',),('typed_signature','closed_bf16_prefix')),args or ('void',),(ret,),meanings[symbol],'source coordinate/sync','one collective round per tile, coordinate no compute charge','native call sites plus actual domains','no hidden memory/cost',refs,'implemented',macro_group=symbol,representation='expanded'))
    receipt=CatalogReceipt('ts-c500.production-rules/3',match,'bf16_prefix',features,(rule,),tuple(irules),tuple(intrinsics),('independent BF16 native word/RNE/NaN/CFG proof mandatory','source mathematical cast not charged again on top of unique format work','no arbitrary helpers/while/search/MMA','no target latency inputs'))
    from ...execution_ir.validation import validate_ir
    validate_ir(ir);return ir,receipt

def _assemble(a,operation,identity):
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
    native=[i for f in a.ll['reachable'] for i in f['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];adds=[i for i in native if i['opcode']==('fmul' if operation=='mul' else 'fadd')]
    need(len(bars)==2 and len(adds)==width and all(adds[j-1]['result'] in adds[j]['operands'] for j in range(1,width)),'compiled prefix/barrier proof')
    need(any(i['opcode']=='phi' and adds[-1]['result'] in i['operands'] for i in native),'native outer carry')
    ts=a.scope('tile_scope','root','loop');ps=a.scope('prefix_scope',ts,'loop');a.sym('tile','i64',ts,'loop');a.sym('j','i64',ps,'loop');a.sym('v','i64',ts,'lane')
    a.domain('tiles',ts,'serial','tile',tiles,'serial_tile','ordered cross-tile carry');a.domain('prefix',ps,'serial','j',width,'serial_prefix','dependent scalar steps');a.domain('phase_lanes',ts,'vector','v',width,'unrolled_conversion','every source element, native conversion lane normalization')
    # Expanded logical per-thread half tile is a proved scalarized view of the
    # MACA half[8] staging array reused over 16 groups, not physical allocation.
    half=a.buffer('tile_storage_view',(width,),'bf16','private',sources=a.src('compile_input','shared_in_local_cast vector groups'))
    base=(s('bx'),e('add',e('mul',s('tile'),c(width)),s('tx')))
    body=[a.move('global_to_shared',x,shared,2,('threads','tiles'),ts,source_indices=base,dest_indices=(c(0),s('tx'))),a.sync('shared_ready',bars[0]['line'],('tiles',),ts)]
    body.append(a.move('shared_to_private',shared,half.id,width*2,('tiles','threads'),ts,source_indices=(c(0),c(0)),role='full tile read by every thread, scalarized staging view'))
    cast=a.math('promote_tile',e('cast',a.load(half.id,(s('v'),)),dtype='fp32'),(half.id,),(tile_f32,),domains=('tiles','threads','phase_lanes'),scope=ts,dest_indices=(s('v'),),role='bf16_word_extension')
    body.append(a.node('promote_vector','vector',ts,children=(cast,),domain='phase_lanes'))
    a.sym('carry_value','fp32',ts,'phi')
    phi=a.node('tile_phi','phi',ts,outputs=('carry_value',),expression=Expr('phi','fp32',(c(identity,'fp32'),a.load(acc))),semantic_role='cross_tile_value_phi')
    body.insert(0,phi)
    update_id=a.math('prefix_update',e(operation,a.load(acc),a.load(tile_f32,(s('j'),)),dtype='fp32'),(acc,tile_f32),(acc,),domains=('tiles','prefix','threads'),scope=ps,dest_indices=(c(0),),role='ordered_prefix_update')
    copy=a.move('prefix_copy',acc,out_f32,4,('tiles','prefix','threads'),ps,source_indices=(c(0),),dest_indices=(s('j'),),role='every prefix value explicitly written at j')
    body.append(a.node('prefix_loop','for',ps,children=(update_id,copy),domain='prefix'))
    halfout=a.buffer('round_storage_view',(width,),'bf16','private',sources=a.src('compile_input','shared_out_local_cast_1 scalarized phase'))
    rounding=a.math('round_output',e('cast',a.load(out_f32,(s('v'),)),dtype='bf16'),(out_f32,),(halfout.id,),domains=('tiles','phase_lanes'),scope=ts,dest_indices=(s('v'),),role='bf16_rne_canonical_nan_format')
    vec=a.node('round_vector','vector',ts,children=(rounding,),domain='phase_lanes')
    body.append(a.node('thread0_output','if',ts,children=(vec,a.move('round_to_shared',halfout.id,sharedout,width*2,('tiles',),ts,dest_indices=(c(0),c(0)))),condition=e('eq',s('tx'),c(0),dtype='bool'),semantic_role='one active thread'))
    body.extend((a.sync('output_ready',bars[1]['line'],('tiles',),ts),a.move('shared_to_global',sharedout,y,2,('tiles','threads'),ts,source_indices=(c(0),s('tx')),dest_indices=base)))
    loop=a.node('tile_loop','for',ts,children=tuple(body),domain='tiles');initial=a.math('init_carry',c(identity,'fp32'),(),(acc,),domains=('threads',),role='constant initialization')
    a.deps.extend((Dependency('prefix_recurrence','carry',update_id,update_id,'carry_value','prefix_loop',1,a.source_all()),Dependency('tile_recurrence','carry',update_id,phi,'carry_value',loop,1,a.source_all()),Dependency('prefix_value_copy','memory',update_id,copy,None,None,0,a.source_all())))
    return a.finish((a.node('thread_region','parallel',children=(initial,loop),domain='threads'),),'scan_prefix')
